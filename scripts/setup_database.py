"""
Create SQLite database with sample retail data.
This becomes a TOOL that the LangGraph agent can use!
"""
import sqlite3
from pathlib import Path
import random
from datetime import datetime, timedelta

DB_PATH = Path("data/retail.db")

def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.executescript("""
        DROP TABLE IF EXISTS sales;
        DROP TABLE IF EXISTS products;
        DROP TABLE IF EXISTS stores;
        
        CREATE TABLE stores (
            store_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            region TEXT NOT NULL
        );
        
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            sku TEXT UNIQUE,
            name TEXT NOT NULL,
            category TEXT,
            price DECIMAL(10,2)
        );
        
        CREATE TABLE sales (
            sale_id INTEGER PRIMARY KEY,
            store_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            sale_date DATE,
            revenue DECIMAL(10,2),
            FOREIGN KEY (store_id) REFERENCES stores(store_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );
    """)
    
    # Insert stores
    stores = [
        (1, "Istanbul Flagship", "Istanbul", "Marmara"),
        (2, "Ankara Central", "Ankara", "Central"),
        (3, "Izmir Coast", "Izmir", "Aegean"),
        (4, "Antalya Mall", "Antalya", "Mediterranean"),
        (5, "Bursa Plaza", "Bursa", "Marmara"),
    ]
    cursor.executemany("INSERT INTO stores VALUES (?,?,?,?)", stores)
    
    # Insert products
    products = [
        (1, "PHONE-001", "iPhone 15 Pro", "Electronics", 999.00),
        (2, "PHONE-002", "Samsung Galaxy S24", "Electronics", 899.00),
        (3, "LAPTOP-001", "MacBook Pro 14", "Electronics", 1999.00),
        (4, "ACC-001", "AirPods Pro", "Accessories", 249.00),
        (5, "WEAR-001", "Nike Air Max", "Apparel", 159.00),
    ]
    cursor.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    
    # Insert sales (last 90 days)
    sales = []
    sale_id = 1
    base_date = datetime.now() - timedelta(days=90)
    
    for day in range(90):
        sale_date = (base_date + timedelta(days=day)).strftime("%Y-%m-%d")
        for _ in range(random.randint(20, 50)):
            store_id = random.randint(1, 5)
            product_id = random.randint(1, 5)
            quantity = random.randint(1, 5)
            price = products[product_id-1][4]
            revenue = price * quantity
            sales.append((sale_id, store_id, product_id, quantity, sale_date, revenue))
            sale_id += 1
    
    cursor.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?)", sales)
    
    conn.commit()
    conn.close()
    print(f"Database created: {DB_PATH}")
    print(f"Total sales records: {len(sales)}")

if __name__ == "__main__":
    create_database()