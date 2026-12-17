from streamlit.testing.v1 import AppTest
from pathlib import Path
import tempfile, shutil
with tempfile.TemporaryDirectory() as tmp:
    for name in ('app.py','database.py','recommendation_math.py','recommender.py','gifts.db'):
        shutil.copyfile(Path(__file__).with_name(name), Path(tmp)/name)
    app = AppTest.from_file(str(Path(tmp)/'app.py'), default_timeout=30).run()
    def click(fragment=None, prefix=None):
        next(b for b in app.button if (fragment and fragment in b.label) or (prefix and (b.key or '').startswith(prefix))).click().run()
        assert not app.exception
    assert not app.exception
    click('Сформировать')
    before = {b.key for b in app.button if (b.key or '').startswith('like-recommendations-')}
    click('следующую')
    after = {b.key for b in app.button if (b.key or '').startswith('like-recommendations-')}
    assert before and after and before.isdisjoint(after)
    app.slider[0].set_value(500).run()
    assert not app.exception and not any((b.key or '').startswith('like-recommendations-') for b in app.button)
    app.text_input(key="new_name").input("Проверка интерфейса")
    click('Создать профиль')
    assert any('Проверка интерфейса' in x.options for x in app.selectbox)
    click(prefix="fav-catalog-")
    click(prefix="dislike-catalog-")
    next(field for field in app.number_input if "Максимальная цена" in field.label).set_value(500)
    next(field for field in app.text_input if "Поиск по названию" in field.label).input("несуществующийтовар").run()
    assert not app.exception
print("OK: запуск, пагинация, смена бюджета, создание профиля, избранное и оценка")
