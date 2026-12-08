from flask import Flask, render_template, request

from config import TOP_K
from search_engine import SearchEngine

app = Flask(__name__)
engine = SearchEngine()


@app.route("/", methods=["GET"])
def index():
    """Obsluguje glowny widok wyszukiwarki, parametry zapytania, model oraz filtry."""
    pass


if __name__ == "__main__":
    pass