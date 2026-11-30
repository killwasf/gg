# RZ-TRADER IQ v0.4 — أول ملف تنفيذي

هذه النسخة تبدأ بتدقيق البيانات واكتشاف مدد الأفق الممكنة من الشموع. وهي **بحثية، محلية، وقراءة فقط**.

- النطاق: IQ Option Binary فقط.
- OTC وRegular: يتم فصلهما حسب بيانات CSV؛ السجلات التي لا تحمل التصنيف تبقى UNKNOWN.
- لا يوجد اتصال بحساب IQ Option ولا إرسال أوامر.
- مدد الانتهاء الناتجة من OHLC هي مدد تقريبية بوحدة عدد الشموع، وليست إثباتاً لمدد عقود Binary المتاحة.
- لا يحتوي هذا الإصدار الأول بعد على تدريب Zeta أو Direction أو Regime؛ هذه مراحل تالية بعد قبول جودة البيانات.

## المتطلبات

Python 3.8 أو أحدث. لا توجد مكتبات خارجية مطلوبة.

## تشغيل تدقيق البيانات

```bash
python RZ_TRADER_IQ_v04.py path/to/candles.csv --output rz_iq_v04_audit.json --expiry-csv rz_iq_v04_expiry_candidates.csv --max-expiry-bars 10
```

الأعمدة المطلوبة: timestamp (أو timestamp_utc)، open، high، low، close.

الأعمدة الموصى بها:
- asset
- market_class بقيمة OTC أو REGULAR
- candle_interval_seconds

يمكن أن يكون timestamp بصيغة ISO-8601 أو epoch seconds أو epoch milliseconds. عند غياب فاصل الشمعة يحاول البرنامج استنتاجه من التباعد الأكثر تكراراً بين الطوابع الزمنية.

## الاختبارات

```bash
python -m unittest discover -s tests -v
```

## حدود علمية

1. لا تصنف بيانات بلا market_class على أنها OTC أو Regular.
2. لا تستنتج ربحية Binary من OHLC وحده.
3. لا تعتبر candle-bar horizons مدد عقود مؤكدة.
4. يجب توفر entry quote وsettlement quote وpayout وقاعدة التعادل قبل تقييم القيمة المتوقعة للعقد.
