# MovieLens ALS Film Recommender

This project runs Hadoop HDFS and Apache Spark with Docker Compose. Spark trains an ALS model once, saves it to HDFS, and a persistent local API serves recommendations by MovieLens user ID.

## Services

- Hadoop 3.4.1: HDFS NameNode and DataNode
- Apache Spark 4.3.0: standalone Master and Worker (the same Spark version used by the local notebooks)
- MovieLens 1M local files are mounted read-only at `/data` in the Hadoop containers
- A recommendation API is published on `http://localhost:8090`

Run the commands below from this project directory (`film-als/`) with Docker Desktop running.

## Notebook experiments and final parameters

Run the numbered notebooks locally, in order, before training the cluster model:

1. `notebooks/01_eksperimen_rank_als_ml1m.ipynb`
2. `notebooks/02_eksperimen_regparam_als_ml1m.ipynb`
3. `notebooks/03_eksperimen_maxiter_als_ml1m.ipynb`
4. `notebooks/04_evaluasi_final_als_ml1m.ipynb`

The first three notebooks select parameters using validation NDCG@10. The fourth evaluates the selected configuration once on the reserved test split. They use a deterministic hash-based 80/10/10 split. The selected parameters are `rank=20`, `regParam=0.05`, and `maxIter=20`. On the local notebook run, the final test RMSE was `0.8488`; ALS achieved Precision@10 `0.0295`, Recall@10 `0.0332`, and NDCG@10 `0.0326`. The popularity reference achieved `0.0893`, `0.0923`, and `0.1202` on those ranking metrics, respectively, so ALS did not outperform that reference in this experiment. Treat these as notebook results, not cluster results. The local notebook environment uses PySpark 4.3.0 and Java 23.0.1, while the official Docker image uses Java 21; Spark's published supported Java versions are 17, 21, and 25. The notebook run succeeded, but use the cluster run as the authoritative deployment result. The deployment script below uses the selected fixed parameters and trains on all ratings.

The older `notebooks/pilot_eksperimen_als_801010.ipynb` is kept as a pilot run; use notebooks 01–04 for the current workflow.

The earlier cluster experiment scripts are preserved in `src/archive/`. Use the numbered notebooks for experiments and `src/train_als.py` only for final cluster training.

## Dataset

The expected local dataset path is `data/ml-1m/`. It must contain `ratings.dat` and `movies.dat`. These files are read from the local mount and uploaded to HDFS for Spark to use.

MovieLens data use terms described in `data/ml-1m/README`. Cite the MovieLens dataset paper in project materials and do not redistribute the dataset without permission.

## First-time setup

### 1. Start HDFS and Spark

```bash
docker compose up -d namenode datanode
docker compose up -d --build spark-master spark-worker
```

The Spark image was changed from 3.5.6 to 4.3.0 to match the notebooks. The first build downloads the new Spark image; it may need additional Docker disk space. The existing HDFS volumes are preserved.

If you already have the older 3.5.6 cluster, run the same build command above, then rerun the final training command in step 3 and recreate the API in step 4. This updates the Spark containers and replaces the saved model using the selected parameters.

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

### 3. Train and save the final ALS model once

After the notebook experiments and final evaluation, this script uses the selected fixed parameters (`rank=20`, `regParam=0.05`, `maxIter=20`) and fits on all MovieLens 1M ratings. It saves the production model at `hdfs:///user/film-als/models/als-v1`. It does not repeat hyperparameter search or test evaluation in the cluster.

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  src/train_als.py
```

The successful run ends with `Model final berhasil disimpan ke HDFS`.

### 4. Start the recommendation API

```bash
docker compose up -d --force-recreate recommendation-api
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

### Get recommendations for a random group of users

The sample endpoint returns up to 10 random known users by default. You can request between 1 and 50 users:

```text
http://localhost:8090/recommendations/sample?count=10
```

Or from a terminal:

```bash
curl "http://localhost:8090/recommendations/sample?count=10"
```

The JSON response contains a `users` array; each entry has a `user_id` and that user's recommendations. Both API endpoints use the same startup cache and do not retrain ALS per request.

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

The HDFS data and saved model persist in Docker named volumes when containers stop. Re-running `train_als.py` trains again and replaces `als-v1`; then recreate `recommendation-api` with `docker compose up -d --force-recreate recommendation-api` so it loads the current model and recomputes its recommendation cache.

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
