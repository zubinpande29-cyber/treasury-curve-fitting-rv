import hashlib
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from run_project import ROOT, X, TENORS, design, nss_fit, spline_fit, positions, pnl, rolling_z, walk_forward


class ResearchTests(unittest.TestCase):
    def test_raw_integrity(self):
        for source in json.loads((ROOT/'data/sources.json').read_text()):
            self.assertEqual(hashlib.sha256((ROOT/'data'/source['file']).read_bytes()).hexdigest(), source['sha256'])
            self.assertTrue(source['url'].startswith('https://home.treasury.gov/'))

    def test_entry_delay(self):
        index = pd.bdate_range('2020-01-01',periods=5)
        z = pd.Series([2,0,0,0,0],index=index)
        w = np.zeros(len(TENORS)); w[0]=1
        p = positions(z,1,w)
        self.assertEqual(p.iloc[:2].abs().sum().sum(),0)
        self.assertEqual(p.iloc[2,0],1)
        self.assertEqual(p.iloc[3,0],0)

    def test_costs_and_sign(self):
        p = pd.DataFrame([[0.,0.],[.5,-.5],[-.5,.5],[0.,0.]])
        dy = pd.DataFrame([[0.,0.],[1.,0.],[1.,0.],[0.,0.]])
        g,c = pnl(p,dy)
        np.testing.assert_allclose(g,[0,-500,500,0])
        np.testing.assert_allclose(c,[0,100,200,100])

    def test_fits(self):
        # Synthetic mathematical fixtures only; never used in project analysis.
        y = design(X,[1.,5.]) @ np.array([4.,-2.,1.,.5])
        fitted,_,_,_ = nss_fit(y)
        self.assertLess(np.sqrt(np.mean((fitted-y)**2)),.001)
        linear = 2+X*.02
        np.testing.assert_allclose(spline_fit(linear),linear,atol=1e-10)

    def test_future_isolation(self):
        idx = pd.bdate_range('2018-01-01', periods=1300)
        rng = np.random.default_rng(7)
        f = pd.Series(rng.normal(size=len(idx)),idx)
        changes = pd.DataFrame(rng.normal(size=(len(idx),len(TENORS))),index=idx,columns=list(TENORS))
        w = np.zeros(len(TENORS)); w[0]=.5; w[-1]=-.5
        z = rolling_z(f)
        altered = f.copy(); altered.loc['2022':] += 100
        np.testing.assert_allclose(z.loc[:'2021'],rolling_z(altered).loc[:'2021'],equal_nan=True)
        _,p,logs = walk_forward(z,w,changes)
        _,q,other = walk_forward(rolling_z(altered),w,changes)
        pd.testing.assert_frame_equal(p.loc[:'2021'],q.loc[:'2021'])
        self.assertEqual([r for r in logs if r['year']<=2021],[r for r in other if r['year']<=2021])

    def test_saved_pnl_reconciliation(self):
        yields = pd.read_csv(ROOT/'outputs/clean_yields_percent.csv', index_col=0, parse_dates=True)
        summary = json.loads((ROOT/'outputs/summary.json').read_text())
        for name in ('butterfly', 'slope'):
            p = pd.read_csv(ROOT/f'outputs/{name}_positions_gross_dv01_fraction.csv', index_col=0, parse_dates=True)
            result = pd.read_csv(ROOT/f'outputs/{name}_pnl.csv', index_col=0, parse_dates=True)
            gross, cost = pnl(p, (yields.diff()*100).reindex(p.index))
            cost.iloc[-1] += p.iloc[-1].abs().sum()*100
            np.testing.assert_allclose(result.gross_usd, gross, atol=1e-8)
            np.testing.assert_allclose(result.cost_usd, cost, atol=1e-8)
            np.testing.assert_allclose(result.net_usd, gross-cost, atol=1e-8)
            self.assertAlmostEqual(result.net_usd.sum(), summary['strategies'][name]['net_pnl_usd'])
            self.assertTrue((p.sum(axis=1).abs()<1e-10).all())
            self.assertTrue((p.abs().sum(axis=1)<=1+1e-10).all())

    def test_pca_orthogonal(self):
        rng=np.random.default_rng(2)
        pc=PCA(3).fit(rng.normal(size=(252,11)))
        np.testing.assert_allclose(pc.components_ @ pc.components_.T,np.eye(3),atol=1e-12)

if __name__=='__main__':
    unittest.main()
