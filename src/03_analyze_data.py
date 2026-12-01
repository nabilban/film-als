"""Run three exploratory analyses on MovieLens 1M with Spark DataFrames."""

from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, explode, split, trim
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
    spark = SparkSession.builder.appName("MovieLens-Exploratory-Analysis").getOrCreate()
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
    )
    movies = (
        spark.read.option("sep", "::")
        .schema(movies_schema)
        .csv(f"{HDFS_DIR}/movies.dat")
        .filter(col("movie_id").isNotNull() & col("title").isNotNull())
    )

    print("\nANALISIS 1: 10 film dengan rating terbanyak (minimal 100 rating)")
    (
        ratings.groupBy("movie_id")
        .agg(count("*").alias("jumlah_rating"), avg("rating").alias("rata_rata_rating"))
        .filter(col("jumlah_rating") >= 100)
        .join(movies, on="movie_id", how="inner")
        .select("movie_id", "title", "jumlah_rating", "rata_rata_rating")
        .orderBy(col("jumlah_rating").desc(), col("title"))
        .show(10, truncate=False)
    )

    print("\nANALISIS 2: rata-rata rating dan jumlah penilaian per genre")
    movie_genres = movies.select(
        "movie_id", explode(split(col("genres"), "\\|")).alias("genre")
    ).filter((col("genre") != "(no genres listed)") & (trim(col("genre")) != ""))
    (
        ratings.join(movie_genres, on="movie_id", how="inner")
        .groupBy("genre")
        .agg(avg("rating").alias("rata_rata_rating"), count("*").alias("jumlah_rating"))
        .orderBy(col("rata_rata_rating").desc(), col("genre"))
        .show(30, truncate=False)
    )

    print("\nANALISIS 3: 10 pengguna paling aktif berdasarkan jumlah rating")
    (
        ratings.groupBy("user_id")
        .agg(count("*").alias("jumlah_rating"), avg("rating").alias("rata_rata_rating"))
        .orderBy(col("jumlah_rating").desc(), col("user_id"))
        .show(10, truncate=False)
    )

    spark.stop()


if __name__ == "__main__":
    main()
