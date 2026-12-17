---
title: Graph Machine Learning for Fraud and AML
source: Study notes (authored for this project)
date: 2026-12-16
category: graph_ml
---

# Graph Machine Learning for Fraud and AML

## Building the graph

A payment network can be represented as a graph G = (V, E):

- **Nodes**: accounts, VPAs, devices, phone numbers, IP addresses, merchants.
- **Edges**: money transfers (directed, weighted by amount and time), and shared-attribute links such as "account A and account B logged in from the same device".

A graph with several node and edge types is called a **heterogeneous graph**.

## Classic graph features

Before deep learning, useful features can be computed directly: in-degree and out-degree, total inflow and outflow, PageRank, clustering coefficient, connected-component size, and the number or fraction of neighbours already labelled as fraud. These features can be fed into a gradient-boosted tree model.

## Graph Convolutional Network (GCN)

A GCN layer updates each node's representation by aggregating its neighbours' features:

H^(l+1) = σ( D̂^(-1/2) Â D̂^(-1/2) H^(l) W^(l) )

where Â = A + I is the adjacency matrix with self-loops, D̂ is its degree matrix, H^(l) holds node features at layer l, W^(l) is a learnable weight matrix and σ is a non-linearity such as ReLU. Stacking k layers lets each node see its k-hop neighbourhood. The symmetric normalisation keeps high-degree nodes from dominating.

## Graph Attention Network (GAT)

A GAT layer learns **how much** to attend to each neighbour instead of weighting them all equally. Attention coefficients are computed from the pair of node features (softmax over neighbours of LeakyReLU(aᵀ[W h_i ‖ W h_j])). This is useful for fraud because a mule's most informative neighbours (for example a known fraud victim) can be weighted more heavily than ordinary counterparties.

## GraphSAGE and scalability

GraphSAGE samples a fixed number of neighbours per node and learns aggregation functions (mean, max-pool, LSTM). Because it is **inductive**, it can embed new accounts that were not present at training time, which matters in payments where new accounts appear every day.

## The Elliptic dataset

Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, released the Elliptic dataset: about 203,769 Bitcoin transactions (nodes) and 234,355 payment flows (edges), with roughly 2% labelled illicit, 21% licit and the rest unknown. Each node has 166 features, and the data is split into 49 time steps. The paper compared logistic regression, random forest and GCN, and found that random forest on node features was a strong baseline, while combining GCN embeddings with features helped. Temporal evaluation showed performance dropping after a dark-market shutdown, an example of concept drift.

## Practical challenges

- **Label scarcity and delay**: confirmed fraud labels are few and arrive late, so semi-supervised learning and label propagation are common.
- **Camouflage**: fraudsters connect to many benign accounts to look normal; neighbour-filtering methods try to counter this.
- **Explainability**: investigators need to know *why* a node was flagged. Methods such as GNNExplainer highlight the subgraph and features that drove a prediction, and these explanations can be passed to an LLM as context to produce a readable case summary.
- **Scale**: payment graphs have hundreds of millions of nodes, which requires mini-batch neighbour sampling and distributed training.
