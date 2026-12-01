# MovieLens ALS project environment

This project uses Docker Compose to run Hadoop HDFS and Apache Spark as a separate environment from the older practicum project.

## Services

- Hadoop 3.4.1: HDFS NameNode and DataNode
- Apache Spark 3.5.6: standalone Master and Worker
- MovieLens 1M local files are mounted read-only at `/data` in the Hadoop containers

The Compose file and configurations are prepared. Start and stop commands will be documented and run as a separate practicum step.

## Dataset

The expected local dataset path is `data/ml-1m/`. The ratings file is `data/ml-1m/ratings.dat`.

MovieLens data use terms described in `data/ml-1m/README`. Cite the MovieLens dataset paper in project materials and do not redistribute the dataset without permission.
