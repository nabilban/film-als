"""Load the saved ALS model and recommend movies for one MovieLens user."""

import argparse

from pyspark.ml.recommendation import ALSModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.sql.types import IntegerType, StringType, StructField, StructType


HDFS_DIR = "hdfs:///user/film-als/movielens"
MODEL_PATH = "hdfs:///user/film-als/models/als-v1"

ratings_schema = StructType(
    [
        StructField("user_id", IntegerType(), nullable=True),
        StructField("movie_id", IntegerType(), nullable=True),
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
    parser = argparse.ArgumentParser(
        description="Muat model ALS tersimpan dan rekomendasikan film untuk satu user ID."
    )
    parser.add_argument("--user-id", type=int, required=True, help="MovieLens user ID")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("MovieLens-ALS-Recommendation-By-ID").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        model = ALSModel.load(MODEL_PATH)
        print(f"Model dimuat dari HDFS: {MODEL_PATH}")

        ratings = (
            spark.read.option("sep", "::")
            .schema(ratings_schema)
            .csv(f"{HDFS_DIR}/ratings.dat")
            .filter(col("user_id").isNotNull() & col("movie_id").isNotNull())
            .select("user_id", "movie_id")
        )
        movies = (
            spark.read.option("sep", "::")
            .schema(movies_schema)
            .csv(f"{HDFS_DIR}/movies.dat")
            .filter(col("movie_id").isNotNull() & col("title").isNotNull())
            .select("movie_id", "title", "genres")
        )

        if not ratings.filter(col("user_id") == args.user_id).limit(1).count():
            print(f"User ID {args.user_id} tidak ditemukan di dataset MovieLens.")
            return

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
            .select("movie_id", "title", "genres", "predicted_rating")
            .orderBy(col("predicted_rating").desc())
            .limit(10)
        )
        rows = recommendation_rows.collect()

        print(f"\n10 rekomendasi untuk user_id={args.user_id} (skor prediksi ALS)")
        if not rows:
            print("Tidak ada rekomendasi baru dari model untuk ID ini.")
            return

        for rank, row in enumerate(rows, start=1):
            print(
                f"{rank:>2}. {row['title']} | {row['genres']} "
                f"| skor ALS: {row['predicted_rating']:.3f}"
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
