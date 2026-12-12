import copy, json, unittest
from pathlib import Path
from pipeline import EXPECTED_SHAPE, TrainOnlyMaxAbsNormalizer

HERE=Path(__file__).parent
FIX=json.loads((HERE/"fixture.json").read_text())
MAN=json.loads((HERE/"manifest.json").read_text())
BY={r["record_id"]:r for r in FIX["records"]}

class AudioTests(unittest.TestCase):
    def setUp(self):
        self.train=[BY[x] for x in MAN["train"]]
        self.transformer=TrainOnlyMaxAbsNormalizer(MAN["train"]).fit(self.train)

    def test_literal_fixture_shape_rate_labels_and_unique_ids(self):
        rs=FIX["records"]
        self.assertEqual(len(rs),6)
        self.assertEqual(len({r["record_id"] for r in rs}),6)
        self.assertEqual([r["label"] for r in rs],[0,1,0,1,0,1])
        self.assertEqual(FIX["channel_time_layout"],"channels_first")
        self.assertEqual(rs[0]["samples"],[[0]*8])
        self.assertEqual(rs[1]["samples"],[[-1,1,-1,1,-1,1,-1,1]])
        for r in rs:
            self.assertEqual(r["sample_rate"],8000)
            self.assertEqual((len(r["samples"]),len(r["samples"][0])),EXPECTED_SHAPE)

    def test_manifest_is_complete_disjoint_and_group_isolated(self):
        assigned={}
        for split,ids in MAN.items():
            for rid in ids:
                self.assertNotIn(rid,assigned); assigned[rid]=split
        self.assertEqual(set(assigned),set(BY))
        groups={}
        for r in FIX["records"]: groups.setdefault(r["group_id"],set()).add(assigned[r["record_id"]])
        self.assertTrue(all(len(s)==1 for s in groups.values()))

    def test_fit_training_only_output_shape_dtype_values(self):
        self.assertEqual(self.transformer.scale,1)
        for r in FIX["records"]:
            out=self.transformer.transform(r)
            self.assertEqual((len(out),len(out[0])),EXPECTED_SHAPE)
            self.assertTrue(all(type(x) is float for c in out for x in c))
        self.assertEqual(self.transformer.transform(BY["zero-03"]),[[0.0]*8])
        self.assertEqual(self.transformer.transform(BY["alternating-03"]),[[-1.0,1.0]*4])

    def test_transform_held_out_never_changes_fitted_state(self):
        before=self.transformer.scale
        held=copy.deepcopy(BY["alternating-03"]); held["samples"]=[[ -1000,1000]*4]
        self.assertEqual(self.transformer.transform(held)[0][0],-1000.0)
        self.assertEqual(self.transformer.scale,before)

    def test_contamination_and_missing_training_input_rejected(self):
        contaminated=self.train+[BY[MAN["test"][0]]]
        for records in (contaminated,self.train[:1]):
            with self.assertRaisesRegex(ValueError,"exactly match the declared training IDs"):
                TrainOnlyMaxAbsNormalizer(MAN["train"]).fit(records)

    def test_mismatched_rate_wrong_shape_ragged_and_nonfinite_rejected(self):
        for key,value,message in [
            ("sample_rate",16000,"sample_rate must be 8000 Hz"),
            ("samples",[[0]*7],"shape must be"),
            ("samples",[[0]*8,[0]*7],"same time length"),
            ("samples",[[float("inf")]+[0]*7],"finite numeric values"),
        ]:
            bad=copy.deepcopy(BY["zero-03"]); bad[key]=value
            with self.assertRaisesRegex(ValueError,message): self.transformer.transform(bad)

    def test_all_zero_train_uses_safe_scale_one(self):
        zeros=[copy.deepcopy(BY["zero-01"]),copy.deepcopy(BY["zero-02"])]
        proc=TrainOnlyMaxAbsNormalizer(["zero-01","zero-02"]).fit(zeros)
        self.assertEqual(proc.scale,1.0)
        self.assertEqual(proc.transform(BY["zero-03"]),[[0.0]*8])

if __name__=="__main__": unittest.main()
