"""Read and inspect the MovieLens 1M files stored in HDFS."""

from pyspark.sql import SparkSession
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
        StructField("user_id", IntegerType(), nullable=False),
        StructField("movie_id", IntegerType(), nullable=False),
        StructField("rating", DoubleType(), nullable=False),
        StructField("timestamp", LongType(), nullable=False),
    ]
)

movies_schema = StructType(
    [
        StructField("movie_id", IntegerType(), nullable=False),
        StructField("title", StringType(), nullable=False),
        StructField("genres", StringType(), nullable=True),
    ]
)


def main() -> None:
    spark = SparkSession.builder.appName("MovieLens-Inspect-Data").getOrCreate()

    ratings = (
        spark.read.option("sep", "::")
        .schema(ratings_schema)
        .csv(f"{HDFS_DIR}/ratings.dat")
    )
    movies = (
        spark.read.option("sep", "::")
        .schema(movies_schema)
        .csv(f"{HDFS_DIR}/movies.dat")
    )

    print("=== Ratings schema ===")
    ratings.printSchema()
    print(f"Jumlah rating: {ratings.count():,}")
    ratings.show(5, truncate=False)

    print("=== Movies schema ===")
    movies.printSchema()
    print(f"Jumlah film: {movies.count():,}")
    movies.show(5, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
