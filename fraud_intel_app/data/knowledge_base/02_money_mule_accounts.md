---
title: Money Mule Accounts - Typology and Detection
source: Study notes (authored for this project)
date: 2026-12-16
category: mule_accounts
---

# Money Mule Accounts

A **money mule** is a person whose bank account is used to receive and move the proceeds of fraud or other crime. Mules create distance between the victim and the criminal, making it hard to trace and recover funds. In UPI fraud, stolen money is typically split across several first-layer mule accounts within minutes, then moved to second- and third-layer accounts, withdrawn as cash or converted to crypto assets.

## How mules are recruited

- **Fake job offers**: "payment processing agent" or "work-from-home" roles that ask the person to receive money and forward it, keeping a commission.
- **Account renting / selling**: people (often students or low-income individuals) sell or rent their account, debit card, SIM and UPI credentials for a fixed fee.
- **Romance and friendship scams**: the victim is manipulated into moving money for a "partner".
- **Synthetic or forged identities**: accounts opened with stolen or fabricated KYC documents, fully controlled by the criminal.

Mules are sometimes classified as *complicit* (know they are laundering), *witting* (ignore obvious warning signs) or *unwitting* (genuinely deceived).

## Behavioural indicators of a mule account

1. **Pass-through behaviour**: large credits are followed by near-equal debits within a short time, leaving a low balance. The ratio of outflow to inflow over 24 hours is close to 1.
2. **Fan-in / fan-out**: many credits from many unrelated senders (fan-in), or a single large credit split into many smaller onward transfers (fan-out).
3. **Account age**: a newly opened or long-dormant account that suddenly receives high-value transfers.
4. **Profile mismatch**: transaction volume inconsistent with the declared occupation or income (for example a student account moving lakhs of rupees per week).
5. **Device and network sharing**: several accounts logged in from the same device, the same IP range or the same SIM; frequent device changes on one account.
6. **VPA churn**: frequent creation of new VPAs or linking the account to many UPI apps.
7. **Complaint linkage**: the account received money from victims who later reported fraud to 1930 / the bank.
8. **Geography**: account opened in one region but operated from a location linked with known fraud hubs.

## Why graphs help

Mule networks are naturally **graphs**: accounts, devices, VPAs and phone numbers are nodes, and transfers or shared attributes are edges. A single account may look normal on its own while its neighbourhood shows strong signals, such as being two hops from a confirmed fraud victim and sharing a device with three other flagged accounts. Graph features (in-degree, out-degree, PageRank, number of flagged neighbours) and Graph Neural Networks can capture these patterns (see the note on graph machine learning).

## Supervisory focus in India

The Reserve Bank of India has repeatedly asked banks to strengthen mule-account detection, and in December 2024 announced **MuleHunter.AI**, an AI/ML model developed by the Reserve Bank Innovation Hub (RBIH) to help banks identify mule accounts. Banks also run periodic KYC updation and transaction monitoring to catch accounts whose behaviour no longer matches their profile.

## Response actions

When a mule account is identified, typical actions include placing a debit freeze or lien on the account, filing a Suspicious Transaction Report (STR) with FIU-IND, tracing and freezing onward transfers, reporting through the National Cybercrime Reporting Portal workflow, and closing the account after due process.
