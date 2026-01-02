## Project Overview

**Project name:** Adaptive Public Works Dispatch & Triage Engine (APW-DTE)

**What it is (plain language):**
Local governments receive large numbers of public-works service requests (e.g., potholes, downed signs, broken streetlights) through systems like 311. Today, these requests are typically triaged using fixed priority rules and dispatched by human supervisors using static, experience-based routing. APW-DTE replaces this with an **AI-driven decision engine** that *automatically prioritizes requests and dynamically assigns crews and routes* throughout the day.

The system does **not** just display information. It actively generates dispatch decisions that reduce response times, lower operating costs, and improve fairness across neighborhoods.

---

## Problem Statement

Local public-works departments face three structural inefficiencies:

1. **Manual or rule-based triage**
   Urgency is often assigned using coarse categories (e.g., “high/medium/low”), which fails to capture real risk differences between requests.

2. **Static scheduling**
   Crews are typically assigned in morning batches, with little ability to adapt when emergencies arise or conditions change.

3. **Inefficient routing and workload imbalance**
   Crews may travel excessive distances, while some neighborhoods experience consistently slower service.

These inefficiencies lead to longer repair times, higher costs, and uneven service quality.

---

## System Goals

The APW-DTE system is designed to:

* Automatically assess the *true urgency* of each service request
* Dynamically assign work to crews as conditions change
* Optimize routes and workloads under real-world constraints
* Reduce response times and operating costs
* Improve equity by limiting extreme service delays in any neighborhood

---

## System Architecture (High-Level)

The system consists of four tightly integrated components:

1. **Data Ingestion Layer** – loads historical and live service-request data
2. **Triage & Priority Model** – predicts risk and urgency
3. **Dynamic Dispatch Optimizer** – assigns crews and routes
4. **Simulation & Evaluation Engine** – validates performance

All components are implemented end-to-end in Python.

---

## Data Model

### Service Request Data

Each request is represented as a structured record:

* `request_id`
* `category` (e.g., pothole, streetlight)
* `latitude`, `longitude`
* `time_reported`
* `neighborhood`
* `historical_escalation_rate`
* `weather_conditions`

### Crew Data

Each crew has:

* `crew_id`
* `current_location`
* `skills` (e.g., electrical, asphalt)
* `equipment`
* `shift_start`, `shift_end`

### Road Network

A graph representation of roads is used to estimate travel times between locations.

---

## Component 1: Triage & Priority Scoring

### Purpose

Replace fixed priority rules with a learned urgency score.

### Method

A supervised machine-learning model predicts the **risk of escalation or harm** if a request is delayed.

**Model type:** Gradient Boosted Trees (e.g., XGBoost or LightGBM)

**Inputs:**

* request category
* location context (schools, traffic density proxies)
* time of day
* weather
* historical outcomes

**Output:**
A continuous priority score `P ∈ [0, 1]` representing urgency.

This allows the optimizer to differentiate between two requests that would otherwise both be labeled “high priority.”

---

## Component 2: Job Duration Estimation

To support realistic scheduling, the system estimates how long each job will take.

**Approach:**

* Train a regression model on historical completion times
* Condition on request type, location, and crew skill match

**Output:**
Estimated service duration with uncertainty bounds.

---

## Component 3: Dynamic Dispatch & Routing Optimizer

### Problem Formulation

The dispatch problem is modeled as a **dynamic vehicle routing problem (VRP) with priorities and constraints**.

### Objective Function

Minimize the weighted sum:

* Average time-to-completion
* Maximum delay for high-priority jobs
* Total crew travel distance
* Priority-weighted overdue risk

### Constraints

* Crew skill and equipment compatibility
* Shift length and labor rules
* Safety-critical jobs must be serviced first
* Fairness constraint limiting extreme neighborhood delays

### Algorithm

* Rolling-horizon optimization (re-solve every 30–60 minutes)
* Solver: Google OR-Tools
* New requests are incorporated mid-day without restarting schedules

### Output

A concrete dispatch plan:

* Which crew handles which request
* In what order
* Along which route

---

## Component 4: Simulation & Backtesting

### Purpose

Demonstrate measurable improvement over existing practices.

### Method

* Replay historical service requests in chronological order
* Compare two systems:

  1. Baseline FIFO or rule-based dispatch
  2. APW-DTE dynamic optimization

### Metrics

* Mean and median time-to-completion
* Percentage of high-priority jobs completed late
* Total miles driven
* Neighborhood service-time disparity

---

## Frontend & Demonstration Interface

The frontend is implemented entirely in Python using **Streamlit**.

### Features

* Interactive map showing requests and crew routes
* Toggle between baseline and AI-optimized dispatch
* Real-time metric comparison
* Timeline replay of a simulated day

The interface exists solely to visualize algorithmic decisions and outcomes.

---

## Evaluation Plan

Success is defined by:

* Statistically significant reductions in response time
* Lower variance in service delays across neighborhoods
* Reduced operational cost proxies (distance, overtime risk)

All claims are supported by backtesting results.

---

## Innovation Summary

APW-DTE is innovative because it:

* Moves beyond dashboards to automated decision-making
* Combines ML-based triage with constrained optimization
* Adapts continuously to new information
* Applies AI directly to local government operations

---

## Implementation Timeline

1. Data preparation & exploration
2. Priority model training
3. Duration estimation model
4. Dispatch optimizer implementation
5. Simulation & evaluation
6. Streamlit demo development

---

## Conclusion

The Adaptive Public Works Dispatch & Triage Engine demonstrates how AI can be used responsibly and effectively to improve government efficiency at the local level. By automating prioritization and dispatch decisions, the system reduces delays, lowers costs, and improves fairness—delivering tangible benefits to communities while showcasing advanced, non-trivial AI methods.
