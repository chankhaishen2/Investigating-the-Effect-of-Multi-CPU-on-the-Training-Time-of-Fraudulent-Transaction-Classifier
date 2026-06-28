# Investigating the Effect of Multi-CPU on the Training Time of Fraudulent Transaction Classifier
1. This repository contains the code for the project of CCS525 Advanced Cloud Computing Platform and my personal extension beyond the project. 
2. This is a group project conducted by Derrick Chew Min Chiang, Aveneash R. Murely and Chan Khai Shen (me). The original group project analyzed the run time of executing the training of a fraudulent credit card transaction classifier using single CPU, multiple CPUs and cloud. 
3. In the group project, I am tasked for the multiple CPUs part. 
4. The multiple CPUs part uses Apache Spark image and is executed using Docker Compose to simulate multi-node distributed processing in several containers within a host machine equipped with an Intel i9-14900Hx processor. 
5. The code for training the fraudulent transaction classifier, which used map reduce to perform over-sampling of the minority class using Synthetic Minority Over-sampling Technique (SMOTE) and Edited Nearest Neighbours (ENN), is taken from https://github.com/SMJajoo/Big-data-Credit-card-fraud-detection. The code is in "main.py". 
6. The imbalanced dataset is from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud. The dataset is not included in this repository because it exceeds the file size limitation of Git Hub.
7. "Dockerfile" specifies the working directory, copy the code and data to the container instances and installs the required Python dependencies and specifies the internal port number (inside the cluster) of the master node.
8. "docker-compose.yml" specifies the image, memory limit, number of CPUs, volume binded to the master and the worker, the number of workers (replicas) and the external port number (outside the cluster, accessible from browser) and internal port number (inside the cluster) of the master node.

# Experiments
1. Under the part that I was tasked for, I conducted two experiments. 
2. The first experiment is fixing the number of CPU per workers as 1 and manipulating the number of workers to be 2, 3, 4, 5 and 6. 
3. The first experiment found that the run time decreases from 2 workers to 3 workers and increases back from 3 workers to 4, 5 and 6 workers. The suspected reason is the increase in the communication overhead outweighs the reduction in run time beyond 3 workers. 
4. The second experiment is fixing the number of workers as 2 and manipulating the number of CPUs per worker to be 1, 2 and 3. 
5. The second experiment found that the run time decreases from 1 CPU per worker to 2 and 3 CPUs per worker. This shows the effect of parallelization. 
6. Comparing 6 workers with 1 CPU each and 2 workers with 3 CPUs each, the run time of latter is significantly shorter than the former. The suspected reason is the communication overhead of multiple CPUs in the same node is significantly faster than that of multiple CPUs in different node. 
7. For both experiments, the total number of CPUs across all workers is capped at 6 because in the code, the dataset is split into 6 clusters and every worker takes 1 or more clusters. If the number of workers is more than the number of clusters, then there are workers that is idle. 
7. Beyond the work that I was tasked for, I extended my experiments to execute the task with single CPU (1 worker with 1 CPU). 
8. It is found that 1 worker with 1 CPU has the longest run time compared to other settings. This shows that parallel processing with multiple CPUs reduces the run time compared to serial processing with single CPU. 

# Hypothesis testing
1. Beyond the project, I personally selected three settings from my experiments, namely 1 worker with 1 CPU, 6 workers with 1 CPU each, and 2 workers with 3 CPUs each, and repeated the runs of these settings for 10 times. 
2. The results of all runs of 1 worker with 1 CPU, 6 workers with 1 CPU each and 2 workers with 3 CPUs each are manually recorded in "run_time_1_worker_1_CPU.csv", "run_time_6_workers_1_CPU.csv" and "run_time_2_workers_3_CPU.csv" respectively. 
3. To verify whether parallelization reduces the run time, Welch's t-test with significance level of 0.05 was conducted to compare the run time of the serial execution (1 worker with 1 CPU) and the fastest parallel execution (2 workers with 3 CPUs each). 
3. After testing the two groups, it is found that the p-value is less than 0.05, so the null hypothesis is rejected. So, it can be said that the run time of parallel processing is shorter than that of serial processing. 
4. To verify whether multiple CPUs in the same node has shorter run time than multiple CPUs in different nodes, Welch's t-test with significance level of 0.05 is conducted to compare two different setting with exactly same total number of CPUs. The two settings are 6 workers with 1 CPU each and 2 workers with 3 CPUs each. 
5. After testing the two groups, it is found that the p-value is less than 0.05, so the null hypothesis is rejected. So, it can be said that the run time of multiple CPUs in the same node is shorter than that of multiple CPUs in different nodes. 
6. The code for performing the aforementioned analysis is in "analysis of results.ipynb".

# User guide
1. Make sure the Windows computer has Windows Sub-system for Linux (WSL) hypervisor, Ubuntu virtual machine, and Docker Desktop application.
2. Open this folder using Visual Studio Code.
3. Go to "docker-compose.yml" to click "run service" button for the master, the worker and the task.
4. Go to "localhost:8080" from browser. From the browser, the progress of the task can be viewed.
5. The container instances can be terminated from Docker Desktop graphical user interface (GUI) when the task is completed.
