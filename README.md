# GLow - A Flower Based GL Strategy
GLow is a novel Gossip Learning (GL) strategy for simulating fully distributed systems using the **Flower Framework**. The implementation is able to simulate a fully decentraliced network composed by virtual network agents (disposed in different toplogies) that perform parameter aggregation with their neighbors. Modularity is an essential part of the system making the usage of different datasets, models and run configurations easy to integrate. Although the [Flower Framework](https://flower.ai/docs/framework/how-to-implement-strategies.html) guidelines for strategy implementation are followed, GLow differs from a centralized FL scheme -- there is no aggregation server and each agent operates as client and server at the same time (P2P). Further explanations of the strategy are found in [GLow - A Novel, Flower-Based Simulated Gossip Learning Strategy](https://www.sciencedirect.com/science/article/pii/S074373152600050X?via%3Dihub) manuscript. Moreover, custom decentralized aggregation algorithms and dynamic run time behavior customization are implemented -- nodes can go up/down, malicious (labels shifted by one) or random (random labels) during simulation execution.

## Directory structure
- **conf (configuration files)**: YAML configuration files
- **conf/topologies (topologies architecture and run time instructions)**: YAML files describing system topology and run time behavior
- **custom_strategies**: Custom GLow strategies -- *GLow_vanilla* (rotating head), *GLow_gossip* (random pairwise gossip) and *GLow_NAvg* (rotating head neighbour averaging)
- **flwr_lib_modifications**: Updated files from internal Flower architecture
- **visualization**: Notebooks to visualize GLow and centralized FL outputs as well as topology architecture (graphs)


## Installation and Dependencies
Built upon Flower 1.30.0 and setuptools v84.0.0 -- using Python 3.12.
The simulator runs on CPU: the simulated agents represent IoT-class devices, and a single device choice keeps runs reproducible across hosts.
As the [pyproject.toml](pyproject.toml) file is present, just run:
```sh 
uv sync
```
> Note: Using [uv](https://docs.astral.sh/uv/guides/install-python/) will setup the whole project and dependencies automatically.

## Dataset
The implementation works with [CIFAR10](https://pytorch.org/vision/main/generated/torchvision.datasets.CIFAR10.html) and [MNIST](https://pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html), selected with the **dataset** key. Both are downloaded on first run into the [.datasets](./.datasets) directory.


>Note: TON_IoT (*'tiot'*) is read from *.datasets/TON_IOT_train_test_datasets/Train_Test_Network_dataset/train_test_network.csv*, which has to be placed manually.
<!--
>Note: RealWorld HAR (*'har'*) is read from *.datasets/dati_realworld/subject_<id>/acc_<activity>_forearm.csv* (8 activities, `num_classes: 8`), which has to be placed manually. Every subject is z-scored, cut into 128-step windows (50% overlap) and 20% of its windows are held out as test.
--->
## Configuration files

Configuration files in GLow are composed by a base file and a topology file.
> Note: The system is designed to parse YAML files.

### Base

Example file located in [conf/base.yaml](conf/base.yaml) following structure:
- **run_name:** str; run name
- **strategy:** str; *'vanilla'* ([GLow_vanilla.py](custom_strategies/GLow_vanilla.py), rotating head) or *'gossip'* ([GLow_gossip.py](custom_strategies/GLow_gossip.py), random pairwise gossip) or *'navg'* ([GLow_NAvg.py](custom_strategies/GLow_NAvg.py), rotating head averages with its neighbours)
- **train_mode:** str (gossip/navg only); *'all'* (every active node trains each round) or *'head_only'* (only the head trains: drawn at random for gossip, round-robin for navg)
- **num_gossip_iterations:** int (gossip only); pairwise exchange attempts per round
- **share_with_neighbors:** bool (navg only); neighbours also receive the head's average (False: only the head)
- **dataset:** str; dataset and its model, select among *'cifar'*, *'mnist'*, *'tiot'*, *'har'*
- **aggregation:** str (vanilla only); aggragation algorithm, select among *'inplace'*, *'score'*, *'score_validation'*, *'approach_2'*, *'approach_2b'*, *'krum'*, *'trimmed_mean'*, *'clipped_gossip'*, *'ubar'*
- **topology:** str; path to yaml file containing system topology
- **runtime**: str; path to file describing run time of simulation (nodes going up/down/sl, becoming malicious/random...). A *down* head wastes its round; an *sl* head trains alone (self-learning); down and sl nodes take no part in other heads' rounds. Every node lists *down*, *up*, *malicious*, *random*, *sl* (round lists, may be empty), *status* and *nature*
- **split_dataset:** str; split dataset among agents, select among *'split_iid_train_common_test'*, *'split_niid_train_common_test'*,*'split_iid_train_iid_test'*, *'split_niid_train_iid_test'*, *'split_niid_train_niid_test'*,
*'split_class_niid_train_common_test'*, *'split_class_niid_train_niid_test'*, *'split_subject_train_subject_test'* (one subject per agent with data; *'har'* only)
- **alpha:** Dirichlet parameter; float for *'split_class_niid_\*'*, float list (one per agent) for *'split_niid_\*'*, ignored by *'split_iid_\*'*
- **num_rounds:** int; total number of communication rounds
- **batch_size:** int; hyperparameter for DataLoader
- **num_classes:** int; output layer size
- **seed:** int, added for replicability
- **warmup_rounds:** int; every participant trains for `warmup_epochs` instead of `config_fit.local_epochs` for the first `warmup_rounds` communication rounds.
- **warmup_epochs:** int; epoch count used during the warm-up window above.
- **config_fit:** hyperparameters
    - **optimizer:** str; *'adam'* or *'sgd'*
    - **lr:** float; learning rate
    - **momentum:** float; momentum (*'sgd'* only)
    - **local_epochs:**  int; epochs to be performed by each agent with local instances (after the warm-up window)

### Topology

Example file located in [conf/topologies/graph_8/graph_1.yaml](conf/topologies/graph_8/graph_1.yaml) following structure:
- **num_clients:** int; total number of agents
- **clients_with_no_data:** int list (optional); containing the IDs of special nodes with no local instances
- **heads:**
    - **h0:** int list; containing neighbor IDs
    - **h1:** int list; containing neighbor IDs
    - **...** 
    - **h<num_clients-1>:** int list; containing neighbor IDs

> Note: Multiple example topologies are located in [topologies](./conf/topologies/) directory; chain, ring_chain, ring, star_chain, graph_8 (8+2 from disconnected to fully connected) and graph_16 (16+4 from disconnected to fully connected) cases.

## Execution instructions

The following execution variants are allowed with their corresponding HPC deployment scripts -- depending on the execution target: (1) Single run unique topology. (2) Multiple simulations multiple topologies.

### Single runs (with arguments)

Following the same structure of [mult_exp.sh](./mult_exp.sh), script [sing_run.sh](./sing_exp.sh) is provided for launching an specific inter-connectied graph generated by [generate_topology.ipynb](./generate_topology.ipynb).

```sh
sh sing_exp.sh main.py <conf_file.yaml> <run_time_file.yaml> <run_name>  <specific topology ID>
```
Example:
```sh
./sing_exp.sh main.py conf/topologies/graph_8/base.yaml conf/topologies/graph_8/runtime.yaml graph_8 1
```
> Note: Topology ID is an integer corresponding to the interconnection degree.

> Note: Deployment script [sing_exp.sh](/sing_exp.sh) has to be configured for Python or Slurm usage.

### Multiple runs (with arguments)

For experiments that involve multiple graphs; e.g., adding edges to an specific number of agents. Deployment is thought to be done using [mult_exp.sh](./mult_exp.sh) script, with topologies generated by [generate_topology.ipynb](./generate_topology.ipynb) and placed in [conf/topologies](./conf/topologies/) directory. Example [graph_8](./conf/topologies/graph_8/), contains 5 topologies with the same number of nodes and configurations, going from fully disconnected to fully connected graphs.

```sh
sh mult_exp.sh main.py <conf_file.yaml> <run_time_file.yaml> <run_name> <number_of_runs>
```
Example:
```sh
./mult_exp.sh main.py conf/topologies/graph_8/base.yaml conf/topologies/graph_8/runtime.yaml graph_8 4
```

A directory named *run_name* is created in [outputs](./outputs/) to store execution results.
> Note: Deployment script [mult_exp.sh](/mult_exp.sh) has to be configured for Python or Slurm usage.

## Topology generator
[generate_topology.ipynb](./generate_topology.ipynb) Allows to easily create YAML files for different topologies. All methods need a positive int specifying the number of inter-connected nodes.
- **generate_chain():**
- **generate_star_chain():**
- **...**
- **generate_from_islands_to_fully_connected():** this method creates itertively all the possible topologies from a disconnected graph to a fully connected one (connecting each node to 2 new neighbors in each iteration)

> Note: All methods admit an optional parameter (int) specifying the number of islands (disconnected nodes).

## Results
The output of each experiment consists in the following files:

- **\<run_id>_partitions.out:** Training and test matrices containing number of instances per class per agent
- **\<run_id>_result_matrix.out:** Matrix of *number_classes * number_classes* per agent with the predictions obtained in the test-set -- raw predictions to compute confussion matrix and further metrics
- **\<run_id>_heads.out:** Test loss, accuracy and F1 obtained by each node head after *n* communication rounds; *loss_test*, *acc_test*, *f1_test*
- **\<run_id>_traces.out:** Training traces per aggregation per agent per communication round --  in a round-robin configuration, the loop of all the agents is considered a round. vanilla: *loss_test*, *acc_test*, *f1_test*, *training_time*, *status*; gossip/navg: *loss_local_test*, *acc_local_test*, *f1_local_test* (agent's own test set), *loss_global_test*, *acc_global_test*, *f1_global_test* (global test set: 20% of every distinct agent test set), *training_time*, *status*
- **\<run_id>_raw.out:** Full output; *round_head_neighbors* (round, head, nodes aggregated), *losses_val* (vanilla: the head's own validation loss, like *losses_test*; gossip/navg: unweighted mean over nodes with a validation set, like *losses_test*), *accuracies_val* (one per evaluated node), *nodes_val* (node of each *accuracies_val* entry; vanilla: *round_head_neighbors* order, gossip/navg: every active node), *losses_test*, *accuracies_test*, *macro_f1_test*, *exec_time_secs*
- **\<run_id>_parameters/:** Directory containing torch parameters per agent after *n* communication rounds; *<agent_id>.pth*
- **\<run_id>_gossip_tracking.csv:** (gossip/navg only) Local and global test loss/accuracy/F1 per agent per round, before (*PRE_GOSSIP*) and after (*POST_GOSSIP*) aggregation; *loss_local_test*, *acc_local_test*, *f1_local_test*, *loss_global_test*, *acc_global_test*, *f1_global_test*

## Visualization

This section is oriented for visualization of the results obtained from *multiple runs*; experiments testing system convergence by the degree of inter-connectivity -- from fully disconnected to fully connected. Moreover, a version for visualizing the results from FedAVG is available as well.

- **8_visualize_results:** Visualize GLow experiments for an 8 agent scenario
- **16_visualize_results:** Visualize GLow experiments for an 16 agent scenario
- **draw_graphs:** Draws graphs from YAML files generated with [generate_topology.ipynb](./generate_topology.ipynb)

## Changes in libraries

Dealing with control nodes with no local data is not a Flower feature. Performing weighted average among network parameters triggers scaling factors realted issues (division by 0). Hence, *aggregate_inplace()*  method of [flwr/server/strategy/aggregate.py](/flwr_lib_modifications/aggregate.py) is modified. Scaling factor for nodes with no local data is set to 1.0 -- no scaling factor applied.

Implementation of additional aggregation methods [flwr/server/strategy/aggregate.py](/flwr_lib_modifications/aggregate.py): *self_learning()*, *aggregate_inplace()*, *aggregate_score()*, *aggregate_score_validation()*, *aggregate_krum()*, *aggregate_score_centroids_2()*.

Ray sizes its actor pool and object store from the whole node rather than from a SLURM allocation, which oversubscribes the job's memory. `main.py`'s `slurm_ray_init_args()` derives the real limits from `SLURM_CPUS_PER_TASK`/`SLURM_MEM_PER_CPU` and passes them to Ray via `backend_config['init_args']`. 

> Note: Optionally set `GLOW_RAY_TMP` (short absolute path, writable from where Python runs) to move Ray's session directory off `/tmp`, and cap `OMP_NUM_THREADS` to match `client_resources`' `num_cpus`.

> Note: This modifications are addressed in [flwr_lib_modifications/aggregate.py](flwr_lib_modifications/aggregate.py), and added to [custom_strategies/GLow_vanilla.py](custom_strategies/GLow_vanilla.py).


## Authors

* **Aitor Belenguer** 

## License

MIT
