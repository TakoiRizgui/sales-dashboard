# 📊 Sales Analytics Dashboard

Interactive dashboard for sales data analysis with Machine Learning predictions.

## 🎯 Features

- **📁 Data Import**: Upload CSV or use sample data
- **🧹 Auto-Cleaning**: Automatic data cleaning and preprocessing
- **📊 Visualizations**: Interactive charts (Plotly)
  - Sales by region/product
  - Time series trends
  - Distribution analysis
  - Correlation heatmaps
- **🤖 ML Predictions**: Random Forest forecasting
  - Model performance metrics
  - 7-day sales forecast
  - Actual vs predicted comparison

## 🚀 Live Demo

**Deployed:** [sales-dashboard.streamlit.app](https://your-app.streamlit.app)

## 💻 Local Installation

```bash
# Clone repository
git clone https://github.com/TakoiRizgui/sales-dashboard.git
cd sales-dashboard

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py
```

## 📸 Screenshots

![Dashboard Overview](screenshots/overview.png)
![ML Predictions](screenshots/predictions.png)

## 🛠️ Technologies

- **Python 3.8+**
- **Streamlit**: Web framework
- **Plotly**: Interactive visualizations
- **scikit-learn**: Machine Learning
- **Pandas**: Data manipulation

## 📊 Data Format

Upload CSV with these columns (minimum):
- `Date`: Date column (YYYY-MM-DD)
- `Sales`: Sales amount (numeric)
- `Region`: Geographic region (optional)
- `Product`: Product category (optional)

## 🎓 Use Cases

- Sales performance monitoring
- Trend analysis
- Regional/Product comparisons
- Sales forecasting
- Business intelligence reporting

## 👤 Author

**Takoi Rizgui**
- Data Scientist | Big Data & AI
- GitHub: [@TakoiRizgui](https://github.com/TakoiRizgui)
- LinkedIn: [Takoi Rizgui](https://linkedin.com/in/takoi-rizgui)

## 📄 License

MIT License - see [LICENSE](LICENSE)

---

**Built with ❤️ using Python and Streamlit**
