import random
from datetime import date, timedelta
import pandas as pd

random.seed(42)
products = [
    ("Aurora Wireless Headphones", "Electronics"), ("Nova Smartwatch", "Electronics"),
    ("Pulse Bluetooth Speaker", "Electronics"), ("Luma Air Purifier", "Home"),
    ("Vertex Laptop Stand", "Accessories"), ("Breeze Coffee Maker", "Home"),
    ("Terra Fitness Tracker", "Fitness"), ("Echo Desk Lamp", "Home"),
    ("Summit Travel Backpack", "Travel"), ("ClearView Monitor", "Electronics")]
positive = ["excellent sound quality", "battery lasts all day", "easy to use", "great value", "comfortable and well designed", "arrived quickly", "customer support was helpful", "works exactly as described", "build feels premium", "highly recommend"]
negative = ["poor quality", "item stopped working", "battery drains quickly", "arrived late", "damaged in shipping", "customer service was unresponsive", "missing parts", "too small", "cheap materials", "hard to use"]
neutral = ["works okay for the price", "good overall but could improve", "average quality", "battery could be better", "delivery took a few days", "mixed experience", "decent design", "setup was somewhat difficult", "nothing exceptional", "acceptable but not great"]
positive_context = ["I use it every day", "The setup was straightforward", "It arrived in good condition", "Performance has been consistent", "The packaging looked secure"]
negative_context = ["I tried it several times", "I contacted support about it", "This happened within the first week", "The issue was reproducible", "I expected better for this price"]
neutral_context = ["After a few weeks of use", "Compared with previous purchases", "For everyday use", "Based on my experience so far", "The product is mostly usable"]
rows=[]
start=date(2025,1,1)
for i in range(1200):
    product, category = random.choice(products)
    sentiment=random.random()
    if sentiment > .55:
        text=random.choice(positive)+". "+random.choice(["I am very satisfied.", "Would buy again.", "It exceeded my expectations.", "Great experience overall."])+ " " + random.choice(positive_context) + "."
        rating=random.choice([4,5,5,5,4])
    elif sentiment > .24:
        text=random.choice(negative)+". "+random.choice(["Very disappointed.", "I expected better.", "I requested a refund.", "Would not buy again."])+" "+random.choice(negative_context)+"."
        rating=random.choice([1,1,2,2,3])
    else:
        text=random.choice(neutral)+". "+random.choice(["I might consider another brand.", "It is usable.", "There is room for improvement."])+" "+random.choice(neutral_context)+"."
        rating=random.choice([3,3,3,4])
    text = text + f" Reference {i+1}."
    rows.append({"review_text":text,"product_name":product,"rating":rating,"date":(start+timedelta(days=random.randint(0,700))).isoformat(),"category":category})
pd.DataFrame(rows).to_csv("data/sample_reviews.csv", index=False)
print("Generated 1200 reviews")
