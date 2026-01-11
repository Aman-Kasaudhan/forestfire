import pickle
import numpy as np 
import pandas as pd
import seaborn as sns
from flask import Flask,render_template,jsonify,request
from sklearn.preprocessing import StandardScaler



application=Flask(__name__)
app=application

# import ridge regressor and standard scaler pickle
ridge_model=pickle.load(open('models/ridge_algerian.pkl','rb'))
regression_model=pickle.load(open('models/regression_algerian.pkl','rb'))
standard_scaler=pickle.load(open('models/scaler_algerian.pkl','rb'))


# @app.route("/")
# def index():
#     return render_template('index.html')


@app.route("/",methods=["GET","POST"])
def predict_datapoint():
     
    if request.method=='POST':
        # temperature=float(request.form.get('temperature'))
        # rh=float(request.form.get('rh'))
        # ws=float(request.form.get('ws'))
        # rain=float(request.form.get('rain'))
        
        # ffmc=float(request.form.get('ffmc'))
        # dmc=float(request.form.get('dmc'))
        # isi=float(request.form.get('isi'))
        
        # classes=float(request.form.get('classes'))
        # region=float(request.form.get('region'))

        features=np.array(
            [[ 
         float(request.form.get('temperature')),
         float(request.form.get('rh')),
         float(request.form.get('ws')),
         float(request.form.get('rain')),
         float(request.form.get('ffmc')),
         float(request.form.get('dmc')),

         float(request.form.get('isi')),
         float(request.form.get('classes')),
         float(request.form.get('region'))
        ]])
        # print(features)
        new_data_scaled=standard_scaler.transform(features)
        # result =ridge_model.predict(new_data_scaled)
        result =regression_model.predict(new_data_scaled)
        return render_template('home.html',results=result[0])

    else:
        return render_template('home.html')

if __name__=="__main__":
    app.run(host='0.0.0.0',debug=True)