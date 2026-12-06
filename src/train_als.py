"""Train the selected MovieLens 1M ALS model on all available ratings and save it to HDFS."""

from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType


HDFS_DIR = "hdfs:///user/film-als/movielens"
MODEL_PATH = "hdfs:///user/film-als/models/als-v1"

# Chosen in notebooks 01-03 using validation NDCG@10.
# FINAL_RANK = 20
# FINAL_REG_PARAM = 0.05
# FINAL_MAX_ITER = 20
RANK = 20
REG_PARAM = 0.05
MAX_ITER = 20

SEED = 42

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)


def main() -> None:
    spark = SparkSession.builder.appName("MovieLens-ALS-Final-Training").getOrCreate()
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
        print(f"Jumlah rating untuk training final: {ratings.count():,}")
        print(
            "Parameter final ALS: "
            f"rank={RANK}, regParam={REG_PARAM}, maxIter={MAX_ITER}, seed={SEED}"
        )
        print("Melatih model pada seluruh rating MovieLens 1M...")
        model = ALS(
            userCol="user_id",
            itemCol="movie_id",
            ratingCol="rating",
            rank=RANK,
            regParam=REG_PARAM,
            maxIter=MAX_ITER,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=SEED,
        ).fit(ratings)

        model.write().overwrite().save(MODEL_PATH)
        print(f"Model final berhasil disimpan ke HDFS: {MODEL_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
