pip install -r requirements.txt
start cmd /k uvicorn app:app --reload
start cmd /k python -m streamlit run ui.py