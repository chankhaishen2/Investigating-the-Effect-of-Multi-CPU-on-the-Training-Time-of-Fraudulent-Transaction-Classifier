# Import all the required libraries
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.linalg import Vectors
from pyspark.ml.feature import VectorAssembler

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("FraudDetection") \
    .master("spark://spark-master:7077") \
    .config("spark.executor.memory", "512m") \
    .getOrCreate()

# Test the connection
print("Spark Session Created Successfully!")

# Load the data
df = spark.read.option("header", True).csv("/app/creditcard.csv")
df = df.drop("Time")

# Cache DataFrame so that we only read it from disk once
df.cache()

# Check the name, datatype and values of columns
df.take(1)

df.count()

# get the list of name of the columns except 'Time' and 'Class'
targets = [i for i in df.schema.names if i not in ["Class"]]
# "Time",
for col in targets:
    df = df.withColumn(col, df['`{}`'.format(col)].cast('float'))

# Cast 'Time' and 'Class' to integer
for col in ["Class"]:
    df = df.withColumn(col, df['`{}`'.format(col)].cast('integer'))

# "Time",
# Check the datatype of columns
df.printSchema()

# Visualize the data
# display(df)

import matplotlib.pyplot as plt

df_count = df.withColumn("Class", df.Class.cast('string')).groupby('Class').count().take(2)
print(df_count)
(x_values, y_values) = zip(*df_count)
plt.bar(x_values, y_values)
plt.title('Histogram of number of non-fraudulent and fradulent transactions')
plt.xlabel('Transactions class')
plt.ylabel('Frequency')
# plt.show()  # Disabled for headless container execution
plt.savefig('/app/histogram.png')
print("Histogram saved to /app/histogram.png")

df_min = df.filter(df.Class == 1)
df_new = df.filter(df.Class == 0).sample(0.3)

un = df_min.union(df_new)

# un.filter(df_new.Class == 0).count()

# df_train, df_test = un.randomSplit([0.7,0.3], seed=1)

df_train, df_test = df.randomSplit([0.7, 0.3], seed=1)

# Note there are two differnt API's for kmeans one for dataframes and another for RDD's
# https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeans.html

# Convert features into a vector column
assembler = VectorAssembler(
    inputCols=["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V11", "V12", "V13", "V14", "V15", "V16",
               "V17", "V18", "V19", "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount"],
    outputCol="features"
)

output = assembler.transform(df_train)
print("Assembled predictor columns to vector column 'features'")
output.select("features", "Class").show(truncate=True)

df_train.drop("time")
a = list(df_train.columns)
# df_train_cluster = pre_smote_df_process(df_train, a, cat_cols=[], target_col = "Class" )
# Apply KMeans clustering using same seed value
import time

start_time = time.time()

kmeans = KMeans().setK(6).setSeed(1) \
    .setFeaturesCol("features") \
    .setPredictionCol("Cluster_no")
kmeansModel1 = kmeans.fit(output)
df_clusters1 = kmeansModel1.transform(output)
# df_clusters1.show(10)

# drop 'features' column
df_clusters1 = df_clusters1.drop("features")

# df_cluster_sub,df_cluster_sub_test= df_clusters1.randomSplit([0.5,0.5], seed=1)

# df_clusters_partition=df_cluster_sub.sort(df_cluster_sub.Cluster_no.desc())
# type(df_clusters_partition)
from pyspark.sql import DataFrame
from pyspark.sql import DataFrameWriter

# df_clusters_partition.repartition(1)

required_partitions = df_clusters1.select('Cluster_no').distinct().count()
print(required_partitions)


def partitioner(x):
    return int(x[0])


df_clusters_partition = df_clusters1.withColumn("Cluster_no", df_clusters1.Cluster_no.cast('string'))
df_clusters_partition = df_clusters_partition.repartition(required_partitions)
df_clusters_partition = df_clusters_partition.rdd.map(lambda x: (x["Cluster_no"], x)).partitionBy(required_partitions,
                                                                                                  partitioner).map(
    lambda x: x[1])
# .partitionBy(required_partitions,partitioner)

df_clusters_partition.getNumPartitions()

df_partition = df_clusters_partition.toDF()

df_partition.rdd.getNumPartitions()

# df_partition.select(spark_partition_id().alias("partitionId")).groupBy("partitionid").count().show()

# countInClusters=df_clusters1.groupBy("Cluster_no").count()

# countInClusters.sort(countInClusters.Cluster_no.desc()).show(400)

df_partition.cache()

column_names = df_partition.columns
column_names.remove("Cluster_no")


def toPandas_partition(instances):
    import pandas as pd
    panda_df = pd.DataFrame(columns=column_names)  # using the global variable

    for instance in instances:  # each instance is of Row type
        dict_row = instance.asDict()
        #         del dict_row['Cluster_no']
        panda_df = panda_df.append(dict_row, ignore_index=True)
    return panda_df


def self_training(partition):
    import pandas as pd
    import numpy as np
    from pyspark.sql import Row

    lab = toPandas_partition(partition)

    X = lab.loc[:, 'V1':'Amount']
    Y = lab.loc[:, "Class"]
    Y = Y.astype('int')

    if len(Y) != sum(Y):
        ratio = sum(Y) / (len(Y) - sum(Y))
    else:
        ratio = 0

    from imblearn.combine import SMOTEENN
    from imblearn.over_sampling import SMOTE

    if ratio > 0 and sum(Y) > 5 and ratio < 1:
        sm2 = SMOTEENN()
        X_res, y_res = sm2.fit_resample(X, Y)
        X_res = X_res.join(y_res)
        return [X_res]
    else:
        return [lab]


from pyspark.sql.functions import col

df_partition = df_partition.drop(col("Cluster_no"))

df_partition.count()

df_final = df_partition.rdd.mapPartitions(self_training).map(lambda x: (1, x)).reduceByKey(lambda x, y: x.append(y))

final = df_final.take(1)[0][1]

final

final['Class'].value_counts()

from pyspark import SparkContext
from pyspark.sql import SQLContext
from pyspark.sql import SparkSession

# Create PySpark SQL context
sql = SQLContext(spark)

# Create PySpark DataFrame from Pandas
finalDF = sql.createDataFrame(final)

end_time = time.time()

from pyspark.ml.classification import RandomForestClassifier

classifier = RandomForestClassifier(featuresCol='features', labelCol='Class')

from pyspark.ml import Pipeline

pipeline = Pipeline(stages=[assembler, classifier])

pipeline_model = pipeline.fit(finalDF)

pred = pipeline_model.transform(df_test)

from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

binary_evaluator = BinaryClassificationEvaluator(labelCol="Class")
total_time = end_time - start_time
print("Test Area Under ROC: " + str(binary_evaluator.evaluate(pred, {binary_evaluator.metricName: "areaUnderROC"})))
print("Test Area Under PR: " + str(binary_evaluator.evaluate(pred, {binary_evaluator.metricName: "areaUnderPR"})))
print("----------------------------------------------------------------")

evaluator_accuracy = MulticlassClassificationEvaluator(labelCol="Class", predictionCol="prediction",
                                                       metricName="accuracy")
print("Accuracy: " + str(evaluator_accuracy.evaluate(pred)))
print("----------------------------------------------------------------")
evaluator_precision = MulticlassClassificationEvaluator(labelCol="Class", predictionCol="prediction",
                                                        metricName="precisionByLabel")
print("Precision: " + str(evaluator_precision.evaluate(pred)))
print("----------------------------------------------------------------")

evaluator_recall = MulticlassClassificationEvaluator(labelCol="Class", predictionCol="prediction",
                                                     metricName="recallByLabel")
print("Recall: " + str(evaluator_recall.evaluate(pred)))
print("----------------------------------------------------------------")

evaluator_f1 = MulticlassClassificationEvaluator(labelCol="Class", predictionCol="prediction", metricName="f1")
print("F1: " + str(evaluator_f1.evaluate(pred)))
print("----------------------------------------------------------------")

print("Total time taken: ", total_time)