# EV Market Analytics Project

An electric-vehicle market analytics project containing:
- **Interactive HTML dashboard** — open `EV_Analytics_Dashboard.html` in a browser. The dashboard includes its chart data in the HTML file.
- **Python analysis** — `ev_market_analysis.py` contains data cleaning, exploratory data analysis, visualizations, and business-insight sections.

## Project structure

```text
EV-Market-Analytics/
├── EV_Analytics_Dashboard.html
├── ev_market_analysis.py
├── requirements.txt
└── README.md
```

## Interactive dashboard

1. Download or clone this repository.
2. Open `EV_Analytics_Dashboard.html` in Chrome, Edge, or another modern browser.
3. Use the dashboard filters, timeline, chart interactions, and settings.

The HTML dashboard is self-contained and does not require Python to view.

## Run the Python analysis

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Add the source dataset

Place the original dataset named **`EV data by country 2026.csv`** in the same folder as `ev_market_analysis.py`.

> The CSV dataset was not included in this ZIP because only the HTML dashboard and Python analysis file were provided. The Python file expects the CSV filename shown above.

### 3. Run the analysis

The Python file uses notebook-style `display()` calls and `# %%` cells. The easiest way to run it is in **VS Code** with the Python and Jupyter extensions:
1. Open the project folder in VS Code.
2. Open `ev_market_analysis.py`.
3. Select the Python environment where the requirements are installed.
4. Run the cells in order.

## Tools and libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- HTML, CSS, JavaScript

## Note

The dashboard and Python analysis are separate deliverables. The HTML dashboard opens independently; the Python analysis requires the source CSV file.
