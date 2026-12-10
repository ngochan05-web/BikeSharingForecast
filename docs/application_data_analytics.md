# Trang Ph?n t?ch d? li?u (B??c 9D.3)

## M?c ti?u v? ph?m vi

Trang tr?nh b?y EDA ?? nghi?m thu ? B??c 4 b?ng c?c aggregate tables, metadata v? PNG ?? l?u. Ph?m vi th?ng k? ???c ??c t? `eda_scope.json`/`eda_report.json` v? gi?i h?n ? outer Train (2011-01-01 00:00 ??n 2012-03-15 23:00). Trang kh?ng ??c observation dataset, ch?y l?i EDA, ho?c t?o nghi?n c?u m?i.

## Ki?n tr?c v? data contract

`bikeflow_app/services/analytics_service.py` x?c minh contract allowlist, digest snapshot 9D.3, checksum SHA-256, path containment, schema CSV/JSON, numeric finiteness, scope/count consistency v? PNG format/dimensions. Contract l? `outputs/application/analytics/analytics_data_contract.json`. B?ng theo ng?y `daily_demand.csv` ?? b? lo?i kh?i allowlist content; tuy v?y, m?t l?n th?m d? schema t?ng qu?t ban ??u ?? ??c nh?m 2 d?ng tr??c khi lo?i b?ng. B?ng kh?ng ???c d?ng trong UI/analysis v? service cu?i kh?ng ??c l?i n?i dung. ??y l? blocking scope violation ???c ghi trong acceptance/handoff. Dataset raw/processed kh?ng ???c m? ho?c b?m.

## N?i dung

`bikeflow_app/ui/analytics_view.py` cung c?p KPI Train, ph?n b? m?c ti?u b?ng artifact g?c, hourly line chart, weekday/hour heatmap, monthly/seasonal/day-type summaries, weather category v? normalized-variable bins, Pearson/Spearman matrices, feature evidence, observation register v? gallery 12 PNG. Interactive charts ch? d?ng c?c b?ng aggregate ?? l?u; figures nguy?n b?n kh?ng b? s?a. Weather/temperature/humidity/windspeed gi? nguy?n m? v? normalized units. Weather category 4 c? c?nh b?o sample nh? khi artifact x?c nh?n. T??ng quan kh?ng ???c di?n gi?i nh?n qu?.

Final feature metadata ???c ??c t? canonical application contract: raw features, parent features, derived features v? transformed count. Historical engineered schema ???c tr?nh b?y ri?ng; kh?ng g?p hai schema ho?c t? ph? duy?t feature decision. Nh?n x?t/decision thu?c sinh vi?n ???c hi?n th? theo tr?ng th?i ?? l?u.

## Gi?i h?n v? provenance

EDA l? m? t? l?ch s? Washington D.C. 2011?2012, kh?ng ph?i d? b?o. C? timestamp thi?u; kh?ng g?n demand=0. Weather quan s?t kh?ng ph?i forecast; category kh?ng ph?i l??ng m?a v?t l?; season mapping/normalized units c? gi?i h?n; nh?m r?t nh? c?n th?n tr?ng. K?t qu? kh?ng x?c nh?n chuy?n giao ??a l?/th?i gian ho?c nhu c?u t?ng tr?m. Academic acceptance v? operational readiness v?n false.

M?i component hi?n th? c? source ID, research step, statistical scope v? checksum status trong contract/provenance table. Khi thi?u ho?c sai integrity, trang hi?n th? l?i thay v? d?ng s? fallback. Kh?ng model load, prediction, fit, transform, dataset access, EDA execution hay external API.

## Runtime v? ki?m th?

Trang ???c ki?m th? b?ng Streamlit AppTest. L?nh runtime: `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501`. Browser screenshot/viewport matrix ???c ghi theo b?ng ch?ng s?n c?; kh?ng g?i AppTest l? screenshot browser. Regression suite v? test inventory n?m trong `outputs/verification/application_9d3_test_inventory.json`.

## Handoff

Handoff 9D.4 ch? m? dashboard/dataset/analytics integration acceptance khi checks b?t bu?c ??t. Trang n?y kh?ng tri?n khai c?c trang Model Evaluation, Prediction, Future Scenarios ho?c Bike Operations v? kh?ng c?p quy?n model/dataset.
