"""Compare ALS ranks on validation data; reserve the test split for final evaluation."""

from time import perf_counter

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType


RATINGS_PATH = "hdfs:///user/film-als/movielens/ratings.dat"
RANKS = (5, 10, 20)
MAX_ITER = 10
REG_PARAM = 0.1
SPLIT_SEED = 42

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)


def main() -> None:
    spark = SparkSession.builder.appName("MovieLens-ALS-Rank-Experiment").getOrCreate()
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
    train, validation, test = [
        part.cache()
        for part in ratings.randomSplit([0.8, 0.1, 0.1], seed=SPLIT_SEED)
    ]
    print(
        f"Train: {train.count():,} | validation: {validation.count():,} | "
        f"test final (reserved): {test.count():,}"
    )

    evaluator = RegressionEvaluator(
        labelCol="rating", predictionCol="prediction", metricName="rmse"
    )

    print(
        "Eksperimen ALS: split train/validation/test=80/10/10 seed=42; "
        "evaluasi rank pada validation; test tidak digunakan di skrip ini; "
        "maxIter=10; regParam=0.1; rank=5,10,20"
    )
    print("rank | RMSE   | waktu latih + evaluasi (detik)")
    print("-----|--------|------------------------------")

    for rank in RANKS:
        started = perf_counter()
        als = ALS(
            userCol="user_id",
            itemCol="movie_id",
            ratingCol="rating",
            rank=rank,
            maxIter=MAX_ITER,
            regParam=REG_PARAM,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=SPLIT_SEED,
        )
        model = als.fit(train)
        predictions = model.transform(validation).dropna(subset=["prediction"])
        rmse = evaluator.evaluate(predictions)
        elapsed = perf_counter() - started
        print(f"{rank:>4} | {rmse:.4f} | {elapsed:.2f}")
        model.userFactors.unpersist()
        model.itemFactors.unpersist()

    train.unpersist()
    validation.unpersist()
    test.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()
