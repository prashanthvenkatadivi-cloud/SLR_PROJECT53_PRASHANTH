'''
this is the back end
'''
import flask
from flask import Flask,render_template,request
import numpy as np
import pickle
import sklearn
with open("SLR_MODEL.pk5","rb") as f:
    m = pickle.load(f) #m -> model
app = Flask(__name__)

@app.route('/')
def check():
    return render_template("index.html")

@app.route("/predict",methods = ['GET','POST'])
def fun3():
    a = [float(i) for i in request.form.values()] # 11
    b = [np.array(a)] #[[11]]
    sol = m.predict(b)[0]  #a = [12] -> a[0] -> 12
    return render_template("index.html", predicion_text = sol)


if __name__ == "__main__":
    app.run(debug=True)