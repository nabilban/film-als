"""Keep Spark and the saved ALS model loaded to serve recommendation requests."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from pyspark.ml.recommendation import ALSModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode, row_number
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)
from pyspark.sql.window import Window


HDFS_DIR = "hdfs:///user/film-als/movielens"
MODEL_PATH = "hdfs:///user/film-als/models/als-v1"
HOST = "0.0.0.0"
PORT = 8090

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


class RecommendationService:
    def __init__(self):
        self.spark = (
            SparkSession.builder.appName("MovieLens-ALS-Recommendation-API")
            .config("spark.driver.host", "recommendation-api")
            .getOrCreate()
        )
        self.spark.sparkContext.setLogLevel("ERROR")

        print("Memuat model ALS dari HDFS...", flush=True)
        self.model = ALSModel.load(MODEL_PATH)
        self.model.userFactors.cache()
        self.model.itemFactors.cache()
        self.known_user_ids = {
            row["id"] for row in self.model.userFactors.select("id").collect()
        }

        print("Memuat data film dan rating dari HDFS...", flush=True)
        self.ratings = (
            self.spark.read.option("sep", "::")
            .schema(ratings_schema)
            .csv(f"{HDFS_DIR}/ratings.dat")
            .filter(col("user_id").isNotNull() & col("movie_id").isNotNull())
            .select("user_id", "movie_id")
            .cache()
        )
        self.movies = (
            self.spark.read.option("sep", "::")
            .schema(movies_schema)
            .csv(f"{HDFS_DIR}/movies.dat")
            .filter(col("movie_id").isNotNull() & col("title").isNotNull())
            .select("movie_id", "title", "genres")
            .cache()
        )

        print("Menghitung dan menyimpan rekomendasi kandidat untuk semua user...", flush=True)
        candidates = (
            self.model.recommendForAllUsers(100)
            .select("user_id", explode("recommendations").alias("recommendation"))
            .select(
                "user_id",
                col("recommendation.movie_id").alias("movie_id"),
                col("recommendation.rating").alias("als_score"),
            )
        )
        already_rated = self.ratings.select("user_id", "movie_id").distinct()
        ranking = Window.partitionBy("user_id").orderBy(col("als_score").desc())
        self.recommendations = (
            candidates.join(already_rated, on=["user_id", "movie_id"], how="left_anti")
            .join(self.movies, on="movie_id", how="left")
            .withColumn("position", row_number().over(ranking))
            .filter(col("position") <= 10)
            .select("user_id", "position", "movie_id", "title", "genres", "als_score")
            .cache()
        )

        # Materialize the model factors, source data, and final lookup table once.
        self.model.userFactors.count()
        self.model.itemFactors.count()
        self.ratings.count()
        self.movies.count()
        print(
            f"Kandidat siap untuk {len(self.known_user_ids):,} user; "
            f"total hasil tersimpan: {self.recommendations.count():,}.",
            flush=True,
        )
        self.model.userFactors.unpersist()
        self.model.itemFactors.unpersist()
        self.ratings.unpersist()
        self.movies.unpersist()
        print("Layanan rekomendasi siap di http://localhost:8090", flush=True)

    def recommend(self, user_id):
        if user_id not in self.known_user_ids:
            return None

        rows = self.recommendations.filter(col("user_id") == user_id).orderBy("position").collect()
        return [
            {
                "movie_id": row["movie_id"],
                "title": row["title"],
                "genres": row["genres"],
                "als_score": round(float(row["als_score"]), 3),
            }
            for row in rows
        ]


class RecommendationHandler(BaseHTTPRequestHandler):
    service = None

    def _send_json(self, status_code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        request = urlparse(self.path)
        if request.path != "/recommendations":
            self._send_json(404, {"error": "Gunakan /recommendations?user_id=ID"})
            return

        values = parse_qs(request.query).get("user_id", [])
        if len(values) != 1:
            self._send_json(400, {"error": "Tambahkan satu parameter user_id angka"})
            return

        try:
            user_id = int(values[0])
        except ValueError:
            self._send_json(400, {"error": "user_id harus berupa angka"})
            return

        try:
            recommendations = self.service.recommend(user_id)
        except Exception as exc:
            self._send_json(500, {"error": f"Gagal membuat rekomendasi: {exc}"})
            return

        if recommendations is None:
            self._send_json(404, {"error": f"User ID {user_id} tidak ditemukan"})
            return

        self._send_json(
            200,
            {"user_id": user_id, "recommendations": recommendations},
        )

    def log_message(self, format_string, *args):
        # Keep the terminal quiet for each request; Spark warnings and errors remain visible.
        return


def main():
    service = RecommendationService()
    RecommendationHandler.service = service
    server = HTTPServer((HOST, PORT), RecommendationHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Menghentikan layanan rekomendasi...", flush=True)
    finally:
        server.server_close()
        service.spark.stop()


if __name__ == "__main__":
    main()
