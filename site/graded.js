function efficiencyFrontier(cost){
 const X=ms=>72+450*ms/Math.ceil(Math.max(...cost.map(r=>+r.median_ms)));
 const Y=ap=>190-155*(ap-.18)/.24;
 let svg='<svg viewBox="0 0 570 240" role="img" aria-label="Validation average precision versus batch prediction milliseconds">';
 for(const ap of [.2,.25,.30,.35,.4])svg+='<path class="grid" d="M72 '+Y(ap)+'H525"/><text x="35" y="'+(Y(ap)+4)+'">'+ap.toFixed(2)+'</text>';
 for(const ms of [0,5,10,15,20,25])svg+='<text x="'+X(ms)+'" y="210">'+ms+'</text>';
 let best=-1,points=[];
 for(const r of cost){if(+r.ap>best){points.push(X(+r.median_ms)+','+Y(+r.ap));best=+r.ap}}
 svg+='<polyline class="reference" fill="none" points="'+points.join(' ')+'"/>';
 for(const r of cost)svg+='<circle cx="'+X(+r.median_ms)+'" cy="'+Y(+r.ap)+'" r="4"><title>'+esc(names[r.model])+' · '+dec(r.ap)+' AP · '+(+r.median_ms).toFixed(2)+' ms</title></circle>';
 return chart('Which models balance score and speed?','Higher points rank flights better. Points farther left score the batch faster. The dashed line connects models for which no faster alternative had equal or higher AP.',svg+'<text x="10" y="16">Validation AP</text><text x="300" y="236" text-anchor="middle">Warm prediction time (ms per 2,048 flights)</text></svg>',cost);
}
async function gradedAnalysis(){
 const [e,profiles]=await Promise.all([data('graded'),data('alert_profiles')]);
 const tabs={B:'Prediction quality',C:'Efficiency',E:'Error patterns'};
 show('<p>Explore how the eleven models rank flights, what each costs to run, and which delays they miss.</p><div class="analysis-tabs" aria-label="Select analysis">'+Object.entries(tabs).map(([k,v])=>'<button data-topic="'+k+'">'+k+' · '+v+'</button>').join('')+'</div><div id="analysis-body"></div>');
 const panel=$('#analysis-body');
 const disclosure=(name,rows)=>'<details><summary>'+esc(name)+'</summary>'+table(rows,name)+'</details>';
 function view(key){
   document.querySelectorAll('[data-topic]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.topic===key)));
   if(key==='C'){
     const cost=e.cost.slice().sort((a,b)=>a.median_ms-b.median_ms);
     panel.innerHTML=section('How much does a prediction cost?','<p>LightGBM reached 0.4000 validation AP with a 0.71 MiB artifact. XGBoost reached 0.4011 with 2.06 MiB. On this machine their median times were about 10 and 9 milliseconds respectively for the same 2,048 flights. Their similar ranking scores leave room to choose by storage or latency needs.</p>'+bars(cost,'model','median_ms',null,Math.ceil(Math.max(...cost.map(r=>+r.median_ms))))+'<p>Bar length shows median milliseconds for 2,048 flights, including preprocessing. Lower is faster. Seven timed predictions followed one warm-up.</p>'+efficiencyFrontier(cost)+disclosure('Timing, size and validation AP',cost.map(r=>({model:r.model,fold_3_seconds:(+r.fold3_s).toFixed(2),fold_4_seconds:(+r.fold4_s).toFixed(2),refit_seconds:r.refit_s||'—',disk_MiB:(+r.size_mib).toFixed(3),batch_ms:(+r.median_ms).toFixed(2),lower_quartile_ms:(+r.p25_ms).toFixed(2),upper_quartile_ms:(+r.p75_ms).toFixed(2),validation_AP:dec(r.ap)})))+'<p>Archived fold times reflect each training environment and timer scope. The warm prediction measurements use the same machine and include each pipeline’s preprocessing.</p>');drawTables();return;
   }
   panel.innerHTML='<label>Model <select id="grade-model">'+options(Object.keys(names))+'</select></label><label>Reporting fold <select id="grade-fold">'+options(['3','4'])+'</select></label><div id="grade-results"></div>';
   $('#grade-model').value='xgboost';
   function update(){
    const m=$('#grade-model').value,f=+$('#grade-fold').value,dest=$('#grade-results');
    if(key==='B'){
     const bins=e.bins.filter(r=>r.model===m&&r.fold===f);
     const N=bins.reduce((n,r)=>n+r.flights,0),L=bins.reduce((n,r)=>n+r.late,0);
     const rows=bins.map(r=>({risk_band:(r.bin*10)+'–'+(r.bin*10+10)+'%',late_share:pct(r.late/L),on_time_share:pct((r.flights-r.late)/(N-L)),predicted:r.sum_probability/r.flights,observed:r.late/r.flights,records:r.flights}));
     const score=e.brier.find(r=>r.model===m&&r.fold===f).brier;
     dest.innerHTML=section('Do the risk estimates match outcomes?','<p>'+esc(names[m])+' scored a mean Brier loss of <b>'+dec(score)+'</b> in fold '+f+'. Brier loss averages squared probability errors, so confident mistakes carry more weight. The observed late rate was '+pct(L/N)+'.</p>'+lineChart(rows.filter(r=>r.records>=300),'predicted','observed',{title:'Predicted versus observed risk',caption:'The diagonal marks perfect calibration. Bins pool three predictions per flight and require at least 300 records to appear in the plot.',xLabel:'Mean predicted probability (%)',yLabel:'Observed late fraction (%)',minX:0,maxX:1,minY:0,maxY:1,percent:true,diagonal:true})+section('Where the two classes overlap','<p>Each pair shows the share of late flights (teal) and on-time flights (ochre) in that risk band. A majority predictor assigns the same score to both classes.</p><div class="separation">'+rows.map(r=>'<div><span>'+r.risk_band+'</span><div><i style="width:'+r.late_share+'"></i><i style="width:'+r.on_time_share+'"></i></div><small>'+r.late_share+' / '+r.on_time_share+'</small></div>').join('')+'</div>')+disclosure('Class separation by predicted risk',rows.map(r=>({risk_band:r.risk_band,share_of_late_flights:r.late_share,share_of_on_time_flights:r.on_time_share,prediction_records:r.records})))+'<p>Compare the class shares within a risk band. A larger share of late flights in high-risk bands indicates separation. The majority baseline assigns one score to all flights in a fold.</p><a href="/models">Explore ROC and precision–recall curves →</a>');
    }else{
      const groups=profiles.filter(r=>r.model===m&&r.fold===f);
      dest.innerHTML=section('Which flights did the alerts miss?','<p>Each model flags its highest-risk tenth. Counts below are averages over seeds 11, 23 and 42. XGBoost missed all 179 delayed fold-4 flights with no prior departures at seed 11. This slice suggests a useful follow-up: how to identify risk before the airport has built up any recent history.</p><label>Compare by <select id="profile-key"></select></label><div id="profile-table"></div>');
      const selector=$('#profile-key');const labels={Origin:'Airport',Reporting_Airline:'Carrier',has_history_T2h:'History available',codes_known_T2h:'Weather codes known',visibility:'Visibility',probability_band:'Probability band',wx_ts_T2h:'Thunderstorm',wx_ra_T2h:'Rain',wx_fg_T2h:'Fog',wx_sn_T2h:'Snow'};
      selector.innerHTML=[...new Set(groups.map(r=>r.feature))].map(k=>'<option value="'+esc(k)+'">'+esc(labels[k]||k)+'</option>').join('');
      const refresh=()=>{const rows=groups.filter(r=>r.feature===selector.value).map(r=>({group:selector.value==='probability_band'?(+r.value*10)+'–'+(+r.value*10+10)+'%':r.value,flights:r.flights,late:r.late,false_alerts:r.fp,missed:r.fn,recall:r.late?pct(r.tp/r.late):'—'}));$('#profile-table').innerHTML=table(rows,'Error profile');drawTables()};selector.onchange=refresh;refresh();
      const o=e.overlap.filter(r=>+r.fold===f);const avg=k=>Math.round(o.reduce((s,r)=>s+Number(r[k]),0)/o.length).toLocaleString();
      dest.insertAdjacentHTML('beforeend',section('Where do models disagree?','<p>Across the three seeds, all eleven models missed an average of <b>'+avg('missed_all')+'</b> delayed flights in fold '+f+'. At least one of XGBoost, LightGBM and CatBoost caught '+avg('boosters_only')+' delays that logistic regression and the decision tree both missed. The reverse comparison found '+avg('simple_only')+'. All models use the same label-blind tie order.</p>'+disclosure('Overlap by seed',o)));
    }drawTables();
   }
   $('#grade-model').onchange=$('#grade-fold').onchange=update;update();
 }
 document.querySelectorAll('[data-topic]').forEach(el=>el.onclick=()=>view(el.dataset.topic));view('B');
}
