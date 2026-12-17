---
title: Federated Learning and Differential Privacy for Fraud Detection
source: Study notes (authored for this project)
date: 2026-12-16
category: federated_learning
---

# Federated Learning and Differential Privacy for Fraud Detection

## The problem

Each bank sees only its own slice of the payment network. A mule account at Bank B receives money from victims at Banks A and C, but no single bank sees the whole pattern. Pooling raw transaction data across banks is usually not possible because of data-protection law (such as India's Digital Personal Data Protection Act, 2023), banking secrecy and competition concerns.

## Federated learning (FL)

In federated learning, a model is trained across many clients (here, banks) **without moving raw data**. Only model updates are shared.

### FedAvg algorithm (McMahan et al., 2017)

1. The server sends the current global model weights w_t to a set of clients.
2. Each client k trains locally on its own data for E epochs and gets new weights w_(t+1)^k.
3. Clients send their weights (or weight updates) to the server.
4. The server computes a weighted average: w_(t+1) = Σ_k (n_k / n) · w_(t+1)^k, where n_k is the number of training examples at client k and n is the total.
5. Repeat for many rounds.

### Horizontal vs vertical FL

- **Horizontal FL**: clients have the same features but different customers (several banks with similar transaction schemas).
- **Vertical FL**: clients hold different features about the same customers (a bank and a telecom operator), which requires private entity alignment.

### Challenges

- **Non-IID data**: banks differ in customer mix and fraud rates, so local models drift apart; methods like FedProx add a proximal term to limit this.
- **Communication cost**: many rounds of sending model weights.
- **Privacy leakage from updates**: gradients can leak information about training records (gradient inversion and membership inference attacks).
- **Poisoning**: a malicious client can send harmful updates; robust aggregation (median, trimmed mean) helps.

## Secure aggregation

Secure aggregation protocols let the server learn only the **sum** of client updates, not individual updates, using cryptographic masking that cancels out when summed.

## Differential privacy (DP)

A randomised algorithm M is (ε, δ)-differentially private if, for any two datasets D and D' differing in one record, and any set of outputs S:

P[M(D) ∈ S] ≤ e^ε · P[M(D') ∈ S] + δ

A smaller ε means stronger privacy. In **DP-SGD**, each example's gradient is clipped to a maximum norm C, and Gaussian noise proportional to C is added before the update. In FL, noise can be added on each client (local DP) or at the server after aggregation (central DP). The trade-off is accuracy: more noise means stronger privacy but a less accurate model, which is especially costly for rare-class problems like fraud.

## Why this matters for payments

Federated approaches would let banks jointly learn mule-account and fraud patterns across institutions while each keeps raw customer data inside its own environment. This makes FL a natural fit for a central payments-infrastructure operator coordinating many member banks.
