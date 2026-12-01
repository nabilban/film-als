"""Check missing, invalid, and duplicate records in MovieLens 1M on HDFS."""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count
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
    spark = SparkSession.builder.appName("MovieLens-Data-Quality-Check").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    ratings = spark.read.option("sep", "::").schema(ratings_schema).csv(
        f"{HDFS_DIR}/ratings.dat"
    )
    movies = spark.read.option("sep", "::").schema(movies_schema).csv(
        f"{HDFS_DIR}/movies.dat"
    )

    ratings_total = ratings.count()
    ratings_missing = ratings.filter(
        col("user_id").isNull()
        | col("movie_id").isNull()
        | col("rating").isNull()
        | col("timestamp").isNull()
    ).count()
    ratings_invalid = ratings.filter(
        col("rating").isNotNull() & ~col("rating").between(0.5, 5.0)
    ).count()
    duplicate_rating_keys = (
        ratings.groupBy("user_id", "movie_id")
        .agg(count("*").alias("rows_per_pair"))
        .filter(col("rows_per_pair") > 1)
        .count()
    )

    movies_total = movies.count()
    movies_missing = movies.filter(
        col("movie_id").isNull() | col("title").isNull()
    ).count()
    duplicate_movie_ids = (
        movies.groupBy("movie_id")
        .agg(count("*").alias("rows_per_id"))
        .filter(col("rows_per_id") > 1)
        .count()
    )

    print("=== Kualitas data ratings.dat ===")
    print(f"Jumlah baris mentah: {ratings_total:,}")
    print(f"Baris dengan kolom wajib kosong: {ratings_missing:,}")
    print(f"Baris dengan rating di luar 0.5-5.0: {ratings_invalid:,}")
    print(f"Pasangan user_id dan movie_id duplikat: {duplicate_rating_keys:,}")
    print(f"Baris rating valid: {ratings_total - ratings_missing - ratings_invalid:,}")

    print("\n=== Kualitas data movies.dat ===")
    print(f"Jumlah baris mentah: {movies_total:,}")
    print(f"Baris dengan ID atau judul kosong: {movies_missing:,}")
    print(f"movie_id duplikat: {duplicate_movie_ids:,}")
    print(f"Baris film valid: {movies_total - movies_missing:,}")

    spark.stop()


if __name__ == "__main__":
    main()
