---
title: Common UPI Fraud Patterns
source: Study notes (authored for this project)
date: 2026-12-16
category: fraud_patterns
---

# Common UPI Fraud Patterns

Unified Payments Interface (UPI) lets a user send money instantly using a Virtual Payment Address (VPA) such as `name@bank`. Speed and convenience are also what make it attractive to fraudsters: once a push payment is authorised with the UPI PIN, the money usually leaves within seconds and is quickly moved onward.

## The golden rule: the PIN is only for sending money

A UPI PIN is required only to **debit** an account. Receiving money never needs a PIN. Most social-engineering scams try to make the victim believe they are *receiving* money while they are actually approving a debit.

## 1. Collect-request (pull payment) fraud

The fraudster sends a "collect request" to the victim's VPA, often disguised as a refund, prize, cashback or payment for an item the victim is selling online. The victim sees a notification and enters the UPI PIN, believing it is needed to receive money. Approving the collect request debits the victim's account.

Red flags: an unexpected collect request, a sender pressuring the victim to "accept quickly", and a request from a buyer who should be *paying* the victim.

## 2. QR-code fraud

Scanning a QR code is used to **pay**, not to receive. Fraudsters posing as buyers on classified-ad platforms send a QR code and ask the seller to scan it "to receive the payment". Scanning and entering the PIN sends money to the fraudster. A variant is tampering with merchant QR stickers at shops so that payments go to the fraudster's VPA.

## 3. Fake customer-care and remote-access (screen-sharing) fraud

Victims search the web for a bank or wallet helpline and find a fake number planted by fraudsters. The "agent" asks them to install a screen-sharing or remote-access app to "fix the problem". With the screen visible, the fraudster reads OTPs and PINs or directly initiates transactions.

## 4. Phishing links and fake payment apps

SMS or messaging-app links lead to cloned banking pages that capture credentials, card details or OTPs. Some links install malicious APKs that read SMS messages and forward OTPs.

## 5. SIM-swap fraud

The fraudster obtains a duplicate SIM for the victim's mobile number (using forged documents or insider help). The victim's phone suddenly loses network. With the number, the fraudster receives OTPs, re-registers UPI on a new device and drains the account. A sudden loss of mobile signal followed by banking alerts is a classic indicator.

## 6. Fake payment screenshots and "accidental transfer" scams

A fraudster shows a doctored screenshot of a successful payment to a merchant, or claims to have sent money "by mistake" and asks for it back, sometimes after sending a small genuine amount to build trust.

## 7. Investment, task and job scams

Victims are lured with work-from-home "tasks" (liking videos, rating hotels) or high-return investment groups. Small payouts build trust; then the victim is asked to deposit increasing amounts that are never returned. The money is typically routed through mule accounts (see the note on money mule accounts).

## Detection signals used by banks and payment apps

- First-time payee combined with an unusually high amount for this customer.
- Collect request from a VPA that has received many complaints, or was created very recently.
- New device binding or SIM change shortly before high-value transfers.
- Many small transactions to many different payees in a short window (velocity).
- Transactions at unusual hours compared with the customer's history.
- Remote-access app detected on the device during the payment session.

## Reporting

In India, victims of cyber financial fraud can call the national helpline **1930** or report at **cybercrime.gov.in**, and should also inform their bank immediately. Reporting quickly matters both for the chance of freezing funds in onward accounts and for the customer's liability (see the note on customer liability).
