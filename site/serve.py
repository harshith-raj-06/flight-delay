"""Local multipage website. Run with the repository's project environment."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import sys,json
import airportsdata
import joblib
import pandas as pd

SITE=Path(__file__).resolve().parent
ROOT=SITE.parent
sys.path.append(str(ROOT))
from preprocessing import FEATURES
ROUTES={'/','/protocol','/additional','/models','/features','/interpretation','/errors','/explorer','/test','/method'}
data=pd.read_csv(ROOT/'final_csv/validation_T2h.csv',usecols=['row_id','FlightDate','scheduled_dep_utc','LATE']+FEATURES).set_index('row_id')
pipe=joblib.load(ROOT/'results/xgboost/model.joblib')


airports = airportsdata.load("IATA")
data["scheduled_dep_utc"] = pd.to_datetime(data["scheduled_dep_utc"], utc=True)


def scenario_options(airport, date):
    day = data.loc[(data.Origin == airport) & (data.FlightDate == date)]
    slots = day.drop_duplicates("scheduled_dep_utc").sort_values("scheduled_dep_utc")
    schedules = day.dropna(subset=["Distance", "CRSElapsedTime"]).sort_values(
        ["Dest", "Reporting_Airline", "scheduled_dep_utc"]
    ).drop_duplicates(["Dest", "Reporting_Airline"])
    return {
        "slots": [{"id": int(i), "label": t.tz_convert(airports[airport]["tz"]).strftime("%H:%M %Z")}
                  for i, t in slots.scheduled_dep_utc.items()],
        "routes": [{"id": int(i), "dest": r.Dest, "carrier": r.Reporting_Airline,
                    "minutes": int(r.CRSElapsedTime)} for i, r in schedules.iterrows()
                   if r.Dest in airports and r.CRSElapsedTime > 0],
    }


def score_scenario(slot_id, route_id, minutes):
    slot, route = data.loc[slot_id], data.loc[route_id]
    if slot.Origin != route.Origin or slot.FlightDate != route.FlightDate:
        raise ValueError("Choose a schedule from the same origin and date.")
    if not 1 <= minutes <= 1440:
        raise ValueError("Scheduled duration must be between 1 and 1440 minutes.")
    inputs = data.loc[[slot_id], FEATURES].copy()
    for column in ("Dest", "Reporting_Airline", "Distance"):
        inputs[column] = route[column]
    arrival = (slot.scheduled_dep_utc + pd.Timedelta(minutes=minutes)).tz_convert(airports[route.Dest]["tz"])
    inputs["arr_hour"] = arrival.hour
    inputs["CRSElapsedTime"] = minutes
    return {"p": float(pipe.predict_proba(inputs)[0, 1]), "arrival": arrival.strftime("%b %d, %H:%M %Z"),
            "distance": int(route.Distance), "route": f"{slot.Origin} → {route.Dest}", "carrier": route.Reporting_Airline}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url=urlsplit(self.path)
        q={k:v[0] for k,v in parse_qs(url.query).items()}
        if url.path=='/api/flights':
            group=data[(data.Origin==q.get('airport','ATL'))&(data.FlightDate==q.get('date','2025-10-13'))]
            result=[{'id':int(i),'label':f'{r.dep_hour:02d}h · {r.Reporting_Airline} → {r.Dest} · #{i}'} for i,r in group.iterrows()]
            return self.send(json.dumps(result).encode(),'application/json')
        if url.path == '/api/scenario-options':
            result = scenario_options(q.get('airport'), q.get('date'))
            return self.send(json.dumps(result).encode(), 'application/json')
        if url.path == '/api/scenario':
            try:
                result = score_scenario(int(q['slot']), int(q['route']), int(q['minutes']))
            except (KeyError, ValueError):
                return self.send_error(400, 'Invalid scenario inputs')
            return self.send(json.dumps(result).encode(), 'application/json')
        if url.path=='/api/predict':
            try:
                i=int(q.get('id','')); row=data.loc[[i]]; r=row.iloc[0]
            except (KeyError, ValueError):
                return self.send_error(404,'Unknown development record')
            result={'route':f'{r.Origin} → {r.Dest}','id':i,'date':r.FlightDate,'p':float(pipe.predict_proba(row[FEATURES])[0,1]),'actual':int(r.LATE),'context':float(data.loc[(data.Origin==r.Origin)&(data.dep_hour==r.dep_hour),'LATE'].mean()),'history':r.prior_mean_delay_60min_T2h,'age':r.wx_obs_age_min_T2h}
            return self.send(pd.Series(result).to_json().encode(),'application/json')
        if url.path in ROUTES:
            path=SITE/'index.html'
        elif url.path in ['/app.js','/graded.js','/style.css'] or url.path in ['/data/'+p.name for p in (SITE/'data').glob('*.json')]:
            path=SITE/url.path[1:]
        else:
            return self.send_error(404)
        self.send(path.read_bytes(),{'.html':'text/html','.js':'application/javascript','.css':'text/css','.json':'application/json'}[path.suffix]+'; charset=utf-8')

    def send(self,payload,kind):
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)


if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',8766),Handler).serve_forever()
