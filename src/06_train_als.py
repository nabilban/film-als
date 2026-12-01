"""Train a baseline Spark MLlib ALS model and show movie recommendations."""

import argparse

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


HDFS_DIR = "hdfs:///user/film-als/movielens"

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)

movies_schema = StructType(
    [
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("genres", StringType(), nullable=True),
    ]
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, default=1, help="User ID for the demo recommendations")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("MovieLens-ALS-Recommender").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    ratings = (
        spark.read.option("sep", "::")
        .schema(ratings_schema)
        .csv(f"{HDFS_DIR}/ratings.dat")
        .filter(
            col("user_id").isNotNull()
            & col("movie_id").isNotNull()
            & col("rating").between(0.5, 5.0)
        )
        .select("user_id", "movie_id", "rating")
    )
    movies = (
        spark.read.option("sep", "::")
        .schema(movies_schema)
        .csv(f"{HDFS_DIR}/movies.dat")
        .filter(col("movie_id").isNotNull() & col("title").isNotNull())
        .select("movie_id", "title", "genres")
    )

    train, test = ratings.randomSplit([0.8, 0.2], seed=42)
    print(f"Jumlah data latih: {train.count():,}")
    print(f"Jumlah data uji: {test.count():,}")

    als = ALS(
        userCol="user_id",
        itemCol="movie_id",
        ratingCol="rating",
        rank=20,
        maxIter=10,
        regParam=0.1,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
    )
    model = als.fit(train)

    predictions = model.transform(test).dropna(subset=["prediction"])
    evaluated_rows = predictions.count()
    evaluator = RegressionEvaluator(
        labelCol="rating", predictionCol="prediction", metricName="rmse"
    )
    rmse = evaluator.evaluate(predictions)
    print(f"Baris uji yang dapat dievaluasi: {evaluated_rows:,}")
    print(f"RMSE ALS (rank=20, maxIter=10, regParam=0.1): {rmse:.4f}")

    user_schema = StructType([StructField("user_id", IntegerType(), nullable=False)])
    target_user = spark.createDataFrame([(args.user_id,)], schema=user_schema)
    recommendations = model.recommendForUserSubset(target_user, 100)
    already_rated = (
        ratings.filter(col("user_id") == args.user_id)
        .select("movie_id")
        .distinct()
    )
    recommendation_rows = (
        recommendations.select(
            "user_id", explode("recommendations").alias("recommendation")
        )
        .select(
            "user_id",
            col("recommendation.movie_id").alias("movie_id"),
            col("recommendation.rating").alias("predicted_rating"),
        )
        .join(already_rated, on="movie_id", how="left_anti")
        .join(movies, on="movie_id", how="left")
        .select("user_id", "movie_id", "title", "genres", "predicted_rating")
        .orderBy(col("predicted_rating").desc())
        .limit(10)
    )

    print(f"\n10 rekomendasi untuk user_id={args.user_id} (berdasarkan prediksi ALS)")
    recommendation_rows.show(10, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
