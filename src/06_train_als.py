"""Train, evaluate, and save the MovieLens ALS model to HDFS."""

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType


HDFS_DIR = "hdfs:///user/film-als/movielens"
MODEL_PATH = "hdfs:///user/film-als/models/als-v1"

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)

def main() -> None:
    spark = SparkSession.builder.appName("MovieLens-ALS-Recommender").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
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
        print("Melatih model ALS satu kali...")
        model = als.fit(train)

        predictions = model.transform(test).dropna(subset=["prediction"])
        evaluated_rows = predictions.count()
        evaluator = RegressionEvaluator(
            labelCol="rating", predictionCol="prediction", metricName="rmse"
        )
        rmse = evaluator.evaluate(predictions)
        print(f"Baris uji yang dapat dievaluasi: {evaluated_rows:,}")
        print(f"RMSE ALS (rank=20, maxIter=10, regParam=0.1): {rmse:.4f}")
        model.write().overwrite().save(MODEL_PATH)
        print(f"Model berhasil disimpan ke HDFS: {MODEL_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
