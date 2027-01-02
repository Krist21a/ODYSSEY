"""Test resumability in a separate temporary directory without replacing the selected policy."""
import tempfile,shutil
import learn as L
def main():
    old=L.D
    h=[L.sha(old/name) for name in ('state.npz','frozen.npz')]
    with L.np.load(old/'state.npz') as data:
        old_steps=int(data['steps']);old_round=int(data['it']);old_n=int(data['episodes']);elite=data['elite'].copy()
    with tempfile.TemporaryDirectory(prefix='resume_',dir=L.HERE/'smoke') as td:
        L.D=L.Path(td)
        shutil.copyfile(old/'state.npz',L.D/'state.npz')
        L.train(old_round+1,3)
        with L.np.load(L.D/'state.npz') as after:
            assert int(after['episodes'])==old_n+21 and int(after['it'])==old_round+1
            L.np.testing.assert_array_equal(after['elite'][:-1],elite)
            steps=int(after['steps'])-old_steps
        row=L.read(L.D/f'update_{old_round+1}.json')
        assert sum(r['steps'] for r in row['rows'])==steps and len(row['rows'])==21
        report=dict(purpose='Isolated restoration of the CEM state. Do not use this run for release selection.',training_steps_added=steps,
                    updates_before=old_round,updates_after=old_round+1,training_episodes_added=21,
                    elite_prefix_matches=True,input_state=h[0],released_policy=h[1],additional_state=L.sha(L.D/'state.npz'),
                    score_by_option=row['scores'])
    L.D=old
    assert h==[L.sha(old/name) for name in ('state.npz','frozen.npz')]
    L.put(L.HERE/'research/resume.json',report)
    print(report)
if __name__=='__main__':
    (L.HERE/'smoke').mkdir(exist_ok=True)
    main()
