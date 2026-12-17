---
title: Transaction Monitoring - Rules and Machine Learning
source: Study notes (authored for this project)
date: 2026-12-16
category: fraud_detection_ml
---

# Transaction Monitoring: Rules and Machine Learning

## Rule-based monitoring

Rules are explicit, explainable conditions written by fraud analysts. Typical examples:

- **Velocity rule**: more than 10 UPI debits in 5 minutes from one account.
- **Amount spike**: amount more than 5x the customer's 90-day average transaction value.
- **New payee + high value**: first transfer to a payee above ₹50,000.
- **Structuring**: several cash deposits just below the reporting threshold within a short period.
- **Device change**: high-value transfer within 24 hours of a new device binding or SIM change.
- **Odd hours**: transactions between 1 a.m. and 5 a.m. for a customer who never transacts at night.

Rules are easy to explain to regulators and quick to deploy against a new scam, but they are brittle: fraudsters learn the thresholds, and rules generate many false positives.

## Machine-learning models

Supervised models such as logistic regression, random forests and gradient-boosted trees (XGBoost, LightGBM) learn fraud patterns from labelled history. Useful feature families:

- **Transaction features**: amount, time of day, channel, merchant category.
- **Behavioural aggregates**: rolling counts and sums over 1 hour, 24 hours, 7 days; deviation from the customer's own baseline.
- **Payee features**: payee account age, number of distinct senders, previous complaints.
- **Device and network features**: device age, number of accounts per device, IP reputation.
- **Graph features**: degree, PageRank, number of flagged neighbours, community membership.

Unsupervised methods such as Isolation Forest and autoencoders help find new, unlabelled patterns.

## Class imbalance

Fraud is rare, often well under 1% of transactions, so accuracy is misleading: a model that predicts "not fraud" for everything is 99.9% accurate and useless. Better metrics are **precision, recall, F1, PR-AUC**, and business metrics such as **fraud amount caught** and **alerts per analyst per day**. Common techniques: class weights, undersampling the majority class, SMOTE oversampling (only on the training split), and focal loss.

## Avoiding leakage

- Split data **by time** (train on earlier months, test on later months), never randomly, because fraud patterns drift.
- Compute rolling features using only information available **before** the transaction.
- Labels (chargebacks, complaints) arrive with delay; recent data may have missing fraud labels.

## Threshold tuning and alert triage

A model outputs a fraud probability. The decision threshold trades off recall (fraud caught) against alert volume. It is usually chosen with a cost matrix, for example the expected loss of a missed fraud versus the cost of reviewing an alert and the customer friction of blocking a genuine payment. Many systems use tiers: low scores pass, medium scores trigger step-up authentication, and high scores are blocked or sent to an analyst.

## Real-time constraints

UPI transactions must be authorised within a few seconds end-to-end, so fraud scoring typically has a budget of tens of milliseconds. Feature stores precompute aggregates, models are kept lightweight, and heavier analysis (graph models, investigations) runs asynchronously or in near-real time.

## Concept drift

Fraud patterns change as fraudsters adapt. Teams monitor feature distributions (for example with the Population Stability Index), score distributions and alert precision over time, and retrain models regularly.
