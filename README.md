# RetainPulse — Quick-Commerce Subscription Churn & Revenue Leakage Analyzer

An end-to-end **India-focused Data Analytics portfolio project & 3-stage SaaS web application (`RetainPulse`)** analyzing **25,000 quick-commerce membership records** across **12 Indian Tier-1 and Tier-2 hubs**, diagnosing **why subscribers cancel**, quantifying **monthly revenue leakage (₹)**, scoring **active at-risk accounts**, and delivering a **zero-backend interactive workspace** with **3 curated Indian demo datasets (34,000+ records total)**, **7 Indian regional languages**, a **Smart CSV Column Mapper**, **View SQL** modal, and **Save PDF Report** export.

- **Live Dashboard:** [shounakmondal7.github.io/customer-churn-analyzer](https://shounakmondal7.github.io/customer-churn-analyzer/)
- **GitHub Repository:** [github.com/ShounakMondal7/customer-churn-analyzer](https://github.com/ShounakMondal7/customer-churn-analyzer)

## Product Preview

![RetainPulse Landing Page](docs/welcome_screen.png)

![RetainPulse Sidebar Workspace — 24,500-Row Quick-Commerce Dashboard](docs/dashboard_overview.png)

---

## Business Problem

Quick-commerce subscription programs (e.g., Blinkit / Zepto Pass / Swiggy One) rely on repeat order frequency and membership renewals to protect unit economics. When delivery SLAs slip or early onboarding fails, subscribers silently disengage and churn—leaking both recurring membership fees and monthly order GMV.

This project answers four core leadership questions:

1. **How much monthly revenue is already leaking to churn across Tier-1 & Tier-2 Indian cities?**
2. **Which cities, plan tiers, and lifecycle cohorts drive the highest churn and revenue loss?**
3. **How severely do operational failures (late deliveries & support tickets) accelerate cancellations?**
4. **Which currently active subscribers are most likely to churn next month, and how much revenue can retention campaigns save?**

---

## Tech Stack

| Layer | Tools Used | Purpose |
| :--- | :--- | :--- |
| **Data Generation & ETL** | Python, `pandas`, `numpy` | Generate realistic messy dataset (`25,000` rows across 12 Indian hubs), run data quality audits, deduplicate, normalize strings, and impute missing values. |
| **Database & Analytics** | SQLite (`sqlite3`), SQL | Store cleaned subscriber records (`subscriptions` & `customer_risk_scores`) and execute analytical queries using `GROUP BY`, `CASE WHEN`, `RANK() OVER (...)`, and chained CTEs. |
| **3-Stage SaaS UI (`RetainPulse`)** | HTML5, CSS3, JavaScript, Chart.js (CDN) | Self-contained, GitHub Pages-ready app (`index.html`) featuring a marketing landing page, frictionless local auth/guest modal, collapsible left-sidebar workspace, **Smart CSV Column Mapper**, **View SQL** modal, **Save PDF Report**, **7 Indian regional languages**, `A / A+ / A++` accessibility scaling, Light / Obsidian-Dark mode, and Top-500 High-Risk preview capping. |
| **Documentation** | Markdown | Plain-English data dictionary and SQL interview walkthrough guides in `docs/`. |

---

## Data Cleaning Summary

Starting from `25,000` raw records in `data/raw_subscriptions.csv`, `scripts/clean_and_load.py` identified and resolved three real-world data quality issues:

- **Duplicate Records Removed (`500` rows / `2.00%`):** Deduplicated on `customer_id` (keeping the first record) *before* computing summary statistics so duplicate rows would not skew medians or revenue totals, leaving **`24,500` unique subscribers**.
- **Inconsistent City Casing & Missing Cities (`36` raw variants across 12 cities, `750` nulls / `3.00%`):** Imputed missing `city` values as `"Unknown"` and standardized casing via `.str.strip().str.title()` (collapsing `"noida"`, `"NOIDA"`, `"Noida"` → `"Noida"`).
- **Missing Order Values (`745` nulls / `2.98%`):** Imputed missing `avg_order_value_inr` entries using the **median (`₹550.88`)** rather than the mean to stay robust against high-basket outliers.
- **Persistence:** Exported `data/clean_subscriptions.csv` and loaded it into `data/churn.db` (`subscriptions` table, `24,500` rows, `0` missing values, `0` duplicates).

---

## Key SQL Findings (`sql/churn_analysis.sql` — 25,000-Row Run)

### 1. Executive KPIs (12-City Dataset)

- **Total Subscribers:** `24,500` (`17,133` active · `7,367` churned)
- **Overall Churn Rate:** **`30.07%`**
- **Total Monthly Revenue:** **`₹12,60,08,575.46`** (`₹12.60 Cr`)
- **Monthly Revenue Lost to Churn:** **`₹3,27,80,826.09`** (`₹3.28 Cr` / **`26.01%`** revenue leakage)

### 2. Operational Friction Is the #1 Churn Driver (`10.7x` Spike)

| Late Deliveries (30d) | Subscribers | Churned | Churn Rate | Avg Support Tickets | Monthly Revenue Lost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0` Late Orders** | 10,277 | 777 | **7.56%** | 0.15 | ₹39,57,209.41 |
| **`1–2` Late Orders** | 9,519 | 2,799 | **29.40%** | 0.77 | ₹1,33,65,611.83 |
| **`3+` Late Orders** | 4,704 | 3,791 | **80.59%** | 1.90 | ₹1,54,58,004.85 |

### 3. City-Level Revenue Leakage (`RANK() OVER` — 12 Hubs + Unknown)

- **Tier-1 Hubs:** **Bengaluru** ranks #1 in revenue lost (**`₹58,51,141.60`**, `30.56%` churn), followed by **#2 Mumbai** (**`₹55,50,279.37`**, `30.41%`), **#3 Delhi** (**`₹40,13,215.06`**, `29.80%`), **#4 Hyderabad** (`₹32,25,477.38`, `31.06%`), **#5 Gurugram** (`₹27,79,812.11`, highest known-city churn rate at **`31.10%`**), **#6 Pune** (`₹23,90,162.95`), **#7 Chennai** (`₹20,61,421.72`), **#8 Noida** (`₹20,13,194.12`), **#9 Kolkata** (`₹13,59,082.72`), and **#11 Ahmedabad** (`₹11,06,142.76`).
- **High-Growth Tier-2 Hubs:** **#12 Jaipur** (`30.93%` churn, `₹8,11,200.92` lost) and **#13 Lucknow** (`29.08%` churn, `₹5,06,978.78` lost).

### 4. Plan Type & Tenure Cohorts

- **Plan Commitment:** `Monthly ₹199` subscribers churn at **`34.57%`** (`₹2,10,54,766.25` lost/mo, `9.54` avg months), compared to **`26.57%`** for `Quarterly ₹499` and **`21.33%`** for `Annual ₹1499` (`16.38` avg months).
- **Lifecycle Risk:** Early-stage subscribers (`1–3m New`) churn fastest at **`36.47%`**, vs. **`32.18%`** (`4–12m Mid`) and **`26.54%`** (`13–24m Loyal`).

### 5. Active Customer Risk Scoring (Chained CTEs, `0–100` Scale)

Active subscribers (`17,133`) were scored on **Late Deliveries (30 pts)** + **Days Since Last Order (30 pts)** + **Support Tickets (25 pts)** + **Plan Flexibility (15 pts)**:

- **High Risk (`60–100`):** **`1,696` customers** (`9.90%`) — **`₹79,58,858.23/month`** (`₹79.59 L`) at risk
- **Medium Risk (`30–59`):** **`5,806` customers** (`33.89%`) — **`₹2,98,10,794.53/month`** at risk
- **Low Risk (`0–29`):** **`9,631` customers** (`56.21%`) — **`₹5,54,58,096.61/month`** healthy revenue

---

## Business Recommendations

1. **SLA Protection & Instant Recovery Credits:** Churn jumps from `7.56%` to `80.59%` at `3+` late deliveries. Trigger automated ₹50–₹100 apology credits and priority rider dispatch as soon as a subscriber hits their **2nd late delivery in 30 days**.
2. **First-90-Day Onboarding Shield:** Target `1–3m` subscribers (`36.47%` churn) with milestone check-ins and a 7-day inactivity win-back nudge before habits break.
3. **Monthly-to-Quarterly/Annual Conversion:** Offer high-frequency `Monthly ₹199` subscribers a targeted upgrade incentive around month 3 to lock in retention (`21.33%` Annual churn vs. `34.57%` Monthly).
4. **Targeted City Ops & VIP Retention:** Prioritize dark-store SLA audits in **Gurugram** (`31.10%` churn) and **Bengaluru** (`₹58.51 L/mo` lost). Saving just `20%` of the `1,696` High-Risk active accounts recovers **`₹15.92 L/month`** (**`₹1.91 Cr/year`**).

---

## 3-Stage SaaS Product Flow (`RetainPulse` — `index.html`)

Open `index.html` in any browser (or deploy directly via **GitHub Pages**):

- **Stage 1 — Marketing Landing Page (`#landingView`):**
  - Sticky top navigation bar with geometric SVG `RetainPulse` logo, smooth-scroll links (`Features`, `How It Works`, `SQL Engine`), `A / A+ / A++` text sizing, 7-language switcher, Light / Obsidian-Dark theme toggle, `Log In`, and `Use Free →` primary CTA.
  - 2-column editorial hero with a dynamic **Product Preview Showcase** (inline SVG churn-spike curve + floating `High-Risk Alert` and `ROI Saved` glass cards populated directly from the Quick-Commerce dataset), 4-card Capabilities Bento Grid, 3-step How It Works section, Final CTA banner, and author footer crediting **Shounak Mondal**.
- **Stage 2 — Frictionless Workspace Access Modal (`#authModal`):**
  - Triggered by `Log In` or `Use Free →`. Lets users enter an optional **Name** and **Role** (`Data Analyst`, `Product Manager`, `Ops Lead`, `Recruiter / Reviewer`) or click **Continue as Guest** with zero typing. Session state is saved locally in `localStorage` (`retainpulse_session`) — no backend server or password required.
- **Stage 3 — Left-Sidebar SaaS Workspace (`#workspaceView`):**
  - Collapsible `240px` left sidebar (mobile slide-in drawer below `1024px`) with personalized user profile chip, navigation items (`Data Hub`, `Executive Overview`, `Leakage & Friction Charts`, `ROI Simulator`, `High-Risk Watchlist`), utility actions (`View SQL Queries`, `Save PDF Report`, `Sign Out`), and a compact Workspace Top Bar with the active dataset pill.
  - **Data Hub (`#wsDataHub`):**
    - **Upload Your Own CSV (100% Private Browser Processing):** Drag & drop or pick any churn CSV. Standard-schema files open immediately; files with custom headers (like Kaggle Telco/SaaS/Banking churn exports: `User_ID`, `Location`, `Contract`, `Tenure`, `MonthlyCharges`, `Churn`) automatically open the **Smart CSV Column Mapper** modal with smart alias pre-matching, live 3-row preview, and optional friction fields defaulting cleanly to `0`.
    - **3 Built-In Indian Demo Datasets (`34,000+` total records):**
      1. **Quick-Commerce Membership (12 Indian Cities):** `24,500` SQL-verified rows (`Monthly ₹199`, `Quarterly ₹499`, `Annual ₹1499`)
      2. **OTT Streaming Subscriptions (India):** `5,000` rows (`Mobile ₹149`, `Super ₹499`, `Premium ₹1499`)
      3. **Fitness & Wellness Club Membership (India):** `4,000` rows (`Monthly ₹999`, `Quarterly ₹2499`, `Annual ₹7999`)
  - **Interactive Analytics (`#dashboardView`):**
    - Dynamic **City** & **Plan Type** filters, 4 KPI cards, 4 **Chart.js** visualizations, **Retention ROI Simulator** (`5%`–`50%`), **Top-500 High-Risk Watchlist** (fast client rendering with full-pool accuracy in KPIs/charts + CSV export), and dynamic **Key Business Recommendations** (**Switch Dataset** returns to the Data Hub anytime).
    - **7 Indian Regional Languages** (`en`, `hi`, `mr`, `kn`, `ta`, `te`, `bn`), **`A / A+ / A++`** text-size accessibility scaling, and **Light / Obsidian-Dark** theme toggle.

---

## Project Structure

```text
Customer-churn-analyzer/
├── index.html                          # Self-contained RetainPulse 3-stage SaaS app (GitHub Pages ready)
├── README.md                           # Project overview & recruiter summary
├── data/
│   ├── raw_subscriptions.csv           # 25,000-row messy synthetic dataset (12 Indian hubs)
│   ├── clean_subscriptions.csv         # 24,500-row cleaned dataset
│   ├── customer_risk_scores.csv        # 17,133 active customers scored 0–100
│   ├── churn.db                        # SQLite DB (tables: subscriptions, customer_risk_scores)
│   └── analysis_outputs/               # 6 BI-ready CSV exports from sql/churn_analysis.sql
├── scripts/
│   ├── generate_data.py                # Generates 25,000 messy rows across 12 Indian hubs
│   ├── clean_and_load.py               # Audits, cleans, and loads SQLite
│   ├── run_analysis.py                 # Executes SQL queries & exports CSVs/risk table
│   └── build_dashboard.py              # Compiles RetainPulse index.html (3-stage UI + 3 demos + Column Mapper + 7 languages)
├── sql/
│   └── churn_analysis.sql              # 6 documented SQLite queries (KPIs, RANK, CASE, CTEs)
└── docs/
    ├── data_dictionary.md              # Column definitions & cleaning walkthrough
    └── sql_interview_guide.md          # Plain-English SQL & risk-scoring interview guide
```

---

## How to Run Locally

```bash
# 1. Install dependencies (if not already installed)
pip install pandas numpy

# 2. Generate messy 25,000-row 12-city dataset, clean it, and load SQLite
python scripts/generate_data.py
python scripts/clean_and_load.py

# 3. Run all 6 SQL analysis queries and score active customers
python scripts/run_analysis.py

# 4. Build the self-contained RetainPulse 3-stage SaaS app
python scripts/build_dashboard.py

# 5. Open index.html directly in your browser or serve locally:
python -m http.server 8000
# Then visit http://localhost:8000/index.html
```
