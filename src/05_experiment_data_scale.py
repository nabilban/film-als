"""Measure ALS accuracy and runtime across nested MovieLens data sizes."""

from time import perf_counter

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, lit, pmod, xxhash64
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType


RATINGS_PATH = "hdfs:///user/film-als/movielens/ratings.dat"
DATA_PERCENTAGES = (25, 50, 100)
RANK = 20
MAX_ITER = 10
REG_PARAM = 0.1

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)


def main() -> None:
    spark = SparkSession.builder.appName("MovieLens-ALS-Data-Scale-Experiment").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    ratings = (
        spark.read.option("sep", "::")
        .schema(ratings_schema)
        .csv(RATINGS_PATH)
        .filter(
            col("user_id").isNotNull()
            & col("movie_id").isNotNull()
            & col("rating").between(0.5, 5.0)
        )
        .select("user_id", "movie_id", "rating")
    )

    # Hash-based sampling gives nested, repeatable subsets across percentages.
    sample_bucket = pmod(xxhash64("user_id", "movie_id"), lit(100))
    split_bucket = pmod(
        xxhash64("user_id", "movie_id", lit("train-test")), lit(100)
    )
    ratings = ratings.withColumn("_sample_bucket", sample_bucket).withColumn(
        "_split_bucket", split_bucket
    )

    evaluator = RegressionEvaluator(
        labelCol="rating", predictionCol="prediction", metricName="rmse"
    )

    # Warm up the worker/JVM with a small fit; this time is excluded from results.
    warmup_data = ratings.filter(col("_sample_bucket") < 1)
    warmup_train = warmup_data.filter(col("_split_bucket") < 80).drop(
        "_sample_bucket", "_split_bucket"
    )
    ALS(
        userCol="user_id",
        itemCol="movie_id",
        ratingCol="rating",
        rank=5,
        maxIter=1,
        regParam=REG_PARAM,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
    ).fit(warmup_train)
    print("Warm-up selesai (tidak termasuk waktu eksperimen).")

    print("\nALS scale experiment: rank=20, maxIter=10, regParam=0.1, split=80/20")
    print("data | total baris | latih | uji | baris dievaluasi | RMSE | waktu (detik)")
    print("-----|-------------|-------|-----|-----------------|------|--------------")

    for percent in DATA_PERCENTAGES:
        sample = ratings.filter(col("_sample_bucket") < percent)
        train = sample.filter(col("_split_bucket") < 80).drop(
            "_sample_bucket", "_split_bucket"
        )
        test = sample.filter(col("_split_bucket") >= 80).drop(
            "_sample_bucket", "_split_bucket"
        )

        started = perf_counter()
        total_rows = sample.count()
        train_rows = train.count()
        test_rows = test.count()

        als = ALS(
            userCol="user_id",
            itemCol="movie_id",
            ratingCol="rating",
            rank=RANK,
            maxIter=MAX_ITER,
            regParam=REG_PARAM,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=42,
        )
        model = als.fit(train)
        predictions = model.transform(test).dropna(subset=["prediction"]).cache()
        evaluated_rows = predictions.agg(count("*").alias("n")).first()["n"]
        rmse = evaluator.evaluate(predictions)
        predictions.unpersist()
        elapsed = perf_counter() - started

        print(
            f"{percent:>3}% | {total_rows:>11,} | {train_rows:>5,} | "
            f"{test_rows:>5,} | {evaluated_rows:>15,} | {rmse:.4f} | {elapsed:.2f}"
        )

    spark.stop()


if __name__ == "__main__":
    main()
