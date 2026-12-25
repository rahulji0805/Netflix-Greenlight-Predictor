import json
import shutil
import subprocess

import pandas as pd
import pytest

from greenlight import data, hook, models as M, pipeline
from greenlight.features import BANNED, FeatureBuilder, add_people, people_features

TITLES = pd.DataFrame(dict(id=["a", "b", "c"], release_year=[2000, 2010, 2010]))
CREDITS = pd.DataFrame(
    [(1, "a", "ACTOR"), (1, "b", "ACTOR"), (2, "b", "ACTOR"), (3, "b", "ACTOR"), (4, "b", "ACTOR"),
     (1, "c", "ACTOR"), (9, "a", "DIRECTOR"), (9, "c", "DIRECTOR")], columns=["person_id", "id", "role"])


def test_people_features_by_hand():
    f = people_features(CREDITS, TITLES)
    assert f.loc["b", "cast_size"] == 4
    assert f.loc["b", "star_power"] == pytest.approx((3 + 1 + 1) / 3)  # 4th billed actor ignored
    assert f.loc["c", "director_exp"] == 2


def test_past_only_ignores_same_year_and_later():
    f = people_features(CREDITS, TITLES, past_only=True)
    assert f.loc["a", "star_power"] == 0
    assert f.loc["c", "star_power"] == 1  # "b" is from the same year
    assert f.loc["c", "director_exp"] == 1


def test_features_have_no_leakage_or_gaps(data_dir):
    df, titles, credits = data.load(data_dir)
    df = add_people(df, credits, titles)
    X = FeatureBuilder().fit(df).transform(df)
    assert not BANNED & set(X.columns)
    assert X.notna().all().all() and len(X) == len(df)
    assert (df["hit"] == (df["imdb_score"] >= 7)).all()


def test_unknown_genre_is_rejected(data_dir):
    df, titles, credits = data.load(data_dir)
    df = add_people(df, credits, titles)
    fb = FeatureBuilder().fit(df)
    bad = df.head(1).assign(genres=[["dramaa"]])
    with pytest.raises(ValueError):
        fb.transform(bad)


def test_split_is_repeatable(data_dir):
    df, *_ = data.load(data_dir)
    (a, b), (c, d) = M.split(df), M.split(df)
    assert list(a) == list(c) and not set(a) & set(b)


def test_hook_parsing():
    assert hook.parse("10") == 10 and hook.parse("Score: 7/10") == 7
    assert pd.isna(hook.parse("no idea"))
    assert "Dark" not in hook.hide_title("In Dark, a child vanishes", "Dark")


@pytest.fixture(scope="module")
def trained(data_dir, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("out")
    with pytest.MonkeyPatch.context() as mp:
        for mod in (pipeline, hook, pipeline.plots):
            mp.setattr(mod, "REPORTS", tmp / "reports")
        result, bundle = pipeline.run(data_dir, update_readme=False, site_path=tmp / "data.json")
        yield tmp, result, bundle


def test_pipeline(trained):
    tmp, result, _ = trained
    e = result["experiments"]
    assert e["Leaky: + votes, TMDB score, popularity"]["auc"] > e["Clean model (random split)"]["auc"]
    assert len(list((tmp / "reports/figures").glob("*.png"))) == 7


def test_useless_hook_score_does_not_help(trained, data_dir):
    h = hook.run(ask=lambda prompt: "7", folder=data_dir, n=200, cache=trained[0] / "hook.csv")
    assert h["cv_f1_gain"] == pytest.approx(0, abs=0.05)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_website_gives_the_same_answer_as_python(trained):
    tmp, _, bundle = trained
    ideas = [dict(name=str(i), type=t, genres=g, runtime=r, seasons=s, production_countries=c, age_certification=a,
                  cast_size=n, star_power=p, director_exp=d)
             for i, (t, g, r, s, c, a, n, p, d) in enumerate([
                 ("SHOW", ["crime", "documentation"], 45, 2, ["IN"], "TV-MA", 8, 1.0, 1),
                 ("MOVIE", ["horror"], 95, 0, ["US", "GB"], "R", 30, 4.5, 3),
                 ("MOVIE", [], 140, 0, [], "Unknown", 0, 2.0, 6)])]
    scored, contrib = pipeline.score_ideas(bundle, ideas)
    js = f"""
      import {{ readFileSync }} from 'node:fs';
      const {{ predict, shap, toVector }} = await import({json.dumps((data.ROOT / "docs/model.js").as_uri())});
      const d = JSON.parse(readFileSync({json.dumps(str(tmp / "data.json"))}));
      const out = {json.dumps(ideas)}.map(i => {{
        const x = toVector(d.meta, {{ ...i, countries: i.production_countries, rating: i.age_certification }});
        return {{ ...predict(d.model, x), shap: [...shap(d.model.classifier, x)] }};
      }});
      console.log(JSON.stringify(out));"""
    out = json.loads(subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout)
    for i, o in enumerate(out):
        assert o["probability"] == pytest.approx(scored["hit_probability"][i], abs=1e-6)
        assert o["score"] == pytest.approx(scored["predicted_imdb"][i], abs=1e-6)
        assert o["shap"] == pytest.approx(list(contrib.iloc[i]), abs=1e-6)
