# Use the official Apache Spark image directly
FROM apache/spark:3.4.1

# Switch to root to install necessary packages
USER root

# Install Python packages
RUN pip install --no-cache-dir pandas matplotlib imbalanced-learn scikit-learn

# Set working directory
WORKDIR /app

# Copy your code and data
COPY main.py /app/main.py
COPY creditcard.csv /app/creditcard.csv

ENV SPARK_MASTER_URL=spark://spark-master:7077
ENV SPARK_HOME=/opt/spark

RUN chown -R spark:spark /app

# Set back to the default spark user
USER spark

# Default command
CMD ["bash"]