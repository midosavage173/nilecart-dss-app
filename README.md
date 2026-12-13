# NileCart Express — Multi-Criteria Decision Support System (DSS Project 2026–2027)

## Team Members
1. **Mohamed Mamdouh Mohamed Ahmed Ahmed Sabra** — Seat No. `29682`
2. **Fares Hesham Gaber Abdelmageed Ahmed** — Seat No. `29666`
3. **Mohamed Ahmed Abdelhameed Ahmed** — Seat No. `29675`
4. **Fares Mohamed Saeed Abdo** — Seat No. `29665`
5. **Ezzeldin Atef Zedan** — Seat No. `29658`
6. **Hana Amgad Alaa Eldin Ali Baleegh** — Seat No. `29714`

---

## Project Overview
This interactive **Decision Support System (DSS)** solves an operational logistics partner selection problem for **NileCart Express (Egypt)** using two core multi-criteria decision-making techniques studied in the course:
1. **Weighted Decision Matrix** *(Lecture 4)* — Linear additive weighted scoring on a 1–5 performance scale.
2. **TOPSIS** *(Lecture 7)* — Vector normalization and Euclidean distance to the Positive Ideal ($A^+$) and Negative Ideal ($A^-$) solutions.
3. **Optional AHP Pairwise Weight Calculator** *(Lecture 6)* — Saaty 1–9 pairwise comparison matrix with automatic Consistency Ratio ($CR < 0.10$) verification.

## Folder Structure
```text
NileCart_DSS_App/
├── app.py                        # Main Streamlit UI (Sections A, B, C, D)
├── algorithms/
│   ├── __init__.py
│   ├── decision_matrix.py        # Weighted Decision Matrix algorithm
│   ├── topsis.py                 # TOPSIS step-by-step algorithm
│   └── ahp.py                    # AHP pairwise weights & CR check
├── data/
│   ├── __init__.py
│   └── case_study.py             # NileCart Express Egypt default case study
├── requirements.txt              # Python dependencies
└── README.md                     # Setup & run instructions
```

## How to Run Locally
1. Open a terminal / PowerShell inside the `NileCart_DSS_App` folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit web application:
   ```bash
   streamlit run app.py
   ```
4. The application will open automatically in your browser at `http://localhost:8501`.
