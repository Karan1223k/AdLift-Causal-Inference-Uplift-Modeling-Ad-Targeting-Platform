# Memo: spend the ad budget on fewer people

**To:** Marketing leadership
**From:** Karan
**Re:** Who should see our ads, and the case for targeting less

---

## The recommendation

**Show ads to the 42% of users our model ranks highest. Stop showing them to the other 58%.**

On a 10-million-user campaign, that means:

| | Advertise to everyone | Advertise to the top 42% |
|---|---|---|
| Ad spend | $200k | **$84k** |
| Extra purchases from ads | 11,508 | **10,918** |
| Profit | $375k | **$462k** |

**+$86k more profit (+23%), on less than half the spend.**

We'd lose about 5% of the extra purchases. We'd save 58% of the money.

---

## Why this works

Here's the thing most ad targeting gets wrong.

It shows ads to people who are *likely to buy*. But many of them would have bought **anyway**, with or without the ad. That money doesn't create sales. It just takes credit for them.

We looked at a real experiment where 14 million people were randomly split into "ads" and "no ads". That let us measure something unusual: not *who buys*, but **who buys because of the ad**.

The answer is surprisingly lopsided.

- For the **top 10%** of users, ads make a big difference, about **7× the average**.
- For the **next 20%** or so, a small difference.
- For **everyone else**, basically none.

So the bottom 58% of users cost about $116k to reach. And they bring in, at best, about $28k worth of extra purchases.

That's the money we'd stop spending.

---

## How sure are we?

Fairly sure, with one caveat.

- The model was tested on **2.8 million users it had never seen**, and it performed just as well as during development.
- The "+23%" holds up statistically. It's not a lucky result.
- **The caveat:** the dollar figures use assumed values ($50 per purchase, $0.02 per user targeted). The *direction* held in all 15 cost scenarios we tried, where targeting everyone was never the best option. But **the exact 42% should be recalculated with our real numbers.** That's a quick job.

---

## What it would take

The pieces are already built:

- **A scoring service** our ad systems can call: "show this person the ad?", answered in milliseconds.
- **A one-command retrain**, so the model doesn't go stale.
- **Weekly monitoring** that raises an alarm if the model stops working.

One thing we'd ask for: **keep 5% of users permanently ad-free, chosen at random.** It costs roughly 5% of the profit gain. In return, it's the only reliable way to know the model is still working. In testing, it caught a failure that every other check missed.

---

## Suggested next step

**Run it as a test first.** Put half the next campaign on the new targeting and half on the current approach, for 4 weeks. Then compare profit.

If it holds up, roll it out.

---

*The full analysis and code are in the [project repository](../README.md). The model's details and limits are in the [model card](model_card.md).*
