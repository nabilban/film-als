# MovieLens ALS Film Recommender

This project runs Hadoop HDFS and Apache Spark with Docker Compose. Spark trains an ALS model once, saves it to HDFS, and a persistent local API serves recommendations by MovieLens user ID.

## Services

- Hadoop 3.4.1: HDFS NameNode and DataNode
- Apache Spark 3.5.6: standalone Master and Worker
- MovieLens 1M local files are mounted read-only at `/data` in the Hadoop containers
- A recommendation API is published on `http://localhost:8090`

Run the commands below from this project directory (`film-als/`) with Docker Desktop running.

## Dataset

The expected local dataset path is `data/ml-1m/`. It must contain `ratings.dat` and `movies.dat`. These files are read from the local mount and uploaded to HDFS for Spark to use.

MovieLens data use terms described in `data/ml-1m/README`. Cite the MovieLens dataset paper in project materials and do not redistribute the dataset without permission.

## First-time setup

### 1. Start HDFS and Spark

```bash
docker compose up -d namenode datanode spark-master spark-worker
```

Wait until all four services show `healthy` or `running`:

```bash
docker compose ps
```

### 2. Upload MovieLens files to HDFS

Run this step if the files are not already in HDFS. The `-f` flag replaces files with the same names, so it is safe to repeat after updating the local dataset.

```bash
docker compose exec namenode hdfs dfs -mkdir -p /user/film-als/movielens
docker compose exec namenode hdfs dfs -put -f /data/ml-1m/ratings.dat /user/film-als/movielens/ratings.dat
docker compose exec namenode hdfs dfs -put -f /data/ml-1m/movies.dat /user/film-als/movielens/movies.dat
```

Confirm the two files are present:

```bash
docker compose exec namenode hdfs dfs -ls /user/film-als/movielens
```

### 3. Train and save the ALS model once

This evaluates ALS and saves the fitted model at `hdfs:///user/film-als/models/als-v1`. The API needs this saved model before it can start.

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  src/06_train_als.py
```

The successful run ends with `Model berhasil disimpan ke HDFS`.

### 4. Start the recommendation API

```bash
docker compose up -d recommendation-api
```

The API loads the saved model and data, computes the top recommendations for all model users, and caches the results. This warm-up takes about a minute in the current single-worker setup. Follow startup progress:

```bash
docker compose logs -f recommendation-api
```

When the log says `Layanan rekomendasi siap di http://localhost:8090`, press **Ctrl+C** to stop following the logs. The API itself keeps running.

## Request recommendations by user ID

Open this URL in a browser, replacing `25` with a MovieLens user ID:

```text
http://localhost:8090/recommendations?user_id=25
```

The response is JSON with up to 10 recommendations, including movie title, genres, and ALS score. The endpoint is bound to the local machine and is not published to the network. The service does not retrain the model for each request; it looks up the cached recommendations.

You can also request the same endpoint from a terminal:

```bash
curl "http://localhost:8090/recommendations?user_id=25"
```

## Start it on later days

Once the dataset and model are in HDFS, start the API and its required services with:

```bash
docker compose up -d recommendation-api
```

Check status or follow the API startup with:

```bash
docker compose ps
docker compose logs -f recommendation-api
```

The HDFS data and saved model persist in Docker named volumes when containers stop. Re-running `06_train_als.py` trains again and replaces `als-v1`; restart `recommendation-api` afterward so it recomputes its recommendation cache.

## Stop services

Stop only the API while leaving HDFS and Spark running:

```bash
docker compose stop recommendation-api
```

Stop all project containers while preserving the HDFS volumes:

```bash
docker compose down
```

Do not add `-v` to `docker compose down` unless you intend to delete the persistent HDFS data and saved model.
