"""Check the lab export against the six synthetic exercises. Python 3.10+."""
import json
import sys
from pathlib import Path

COMMIT = 'ca97e7d96849d76ee5459cce69d433e7a9f75e51'
# Calls, errors, longest identical run, truncated, scorable session, scorable turns.
EXPECTED = {
    'retry': (2, 1, 2, False, True, [True]),
    'no_error': (2, 0, 2, False, True, [True]),
    'approval': (1, 0, 1, False, True, [False, False]),
    'loop': (3, 0, 3, False, True, [True]),
    'truncated': (1, 0, 1, True, False, [False, True]),
    'history': (1, 0, 1, False, True, [True, True]),
}


def require(value, label):
    if not value:
        raise ValueError(label)


def trace_parts(turn):
    return [(e['content']['role'], e['content']['parts'][0])
            for e in turn['events']]


def check_traces(cases):
    for name, case in cases.items():
        session = case['v_eval_session'][0]
        timeline = session['trace']['turns']
        turns = case['v_eval_turn']
        require(len(timeline) == len(turns), name + ' trace cardinality')
        for i, turn in enumerate(turns):
            nested, = turn['trace']['turns']
            require(nested['events'] == timeline[i]['events'], name + ' trace events')
            require(turn['invocation_id'] == nested['turn_id'] == timeline[i]['turn_id'],
                    name + ' trace attribution')

    def parts(case, index=0):
        return trace_parts(cases[case]['v_eval_session'][0]['trace']['turns'][index])

    price_call = ('model', {'function_call': {'name': 'price_lookup', 'args': {'item': 'A17'}}})
    failure = ('user', {'function_response': {
        'name': 'price_lookup', 'response': {'error': 'timeout'}}})
    success = ('user', {'function_response': {
        'name': 'price_lookup', 'response': {'price': '$24'}}})
    require(parts('retry')[1:-1] == [price_call, failure, price_call, success],
            'retry trajectory')
    require(parts('no_error')[1:-1] == [price_call, price_call, success],
            'dropped error control')
    require(parts('approval')[0][0] == 'user' and len(parts('approval')) == 4,
            'approval pause')
    require(parts('approval')[-1] == ('model', {'function_call': {
        'name': 'adk_request_confirmation', 'args': {'order': 'A17'}}}), 'request')
    require(parts('approval', 1)[0] == ('user', {'function_response': {
        'name': 'adk_request_confirmation', 'response': {'confirmed': True}}}), 'resume')


def verify(lab):
    require(lab['commit'] == COMMIT, 'unexpected ADK revision')
    cases = lab['cases']
    require(cases.keys() == EXPECTED.keys(), 'missing or extra cases')
    bad, good = (lab['allowlist'][k] for k in ('missing_tool_error', 'complete'))
    require(bad['accepted'] is False and 'missing: [TOOL_ERROR]' in bad['error'],
            'missing error must reject the config')
    require(good['accepted'] is True and good['error'] is None, 'full config rejected')
    require(bad['events'] and 'TOOL_ERROR' not in bad['events']
            and set(good['events']) == set(bad['events']) | {'TOOL_ERROR'},
            'allowlist control')
    fixture = json.loads(Path(__file__).with_name('lab_fixtures.json').read_bytes())
    for name, (calls, errors, run, clipped, session_ready, ready) in EXPECTED.items():
        case = cases[name]
        for e, spec in zip(case['events'], fixture[name], strict=True):
            require(e['event_type'] == spec['event_type'] and e['content'] == spec['content']
                    and e['invocation_id'] == f"i{spec['turn']}"
                    and e.get('error_message') == spec.get('error_message')
                    and e['is_truncated'] is spec.get('is_truncated', False), name + ' input')
        session, = case['v_eval_session']
        turns = case['v_eval_turn']
        require(session['turn_count'] == len(turns) == len(ready), name + ' rows')
        tool = 'check_order' if name in ('approval', 'loop') else 'price_lookup'
        for i, row in enumerate([session] + turns):
            # In these fixtures only the first turn contains tool calls.
            first = i < 2
            require(row['session_id'] == name and (not i or row['turn_index'] == i - 1),
                    name + ' scope')
            require(row['eval_ready'] is (session_ready if not i else ready[i - 1])
                    and row['has_truncated_content'] is (first and clipped), name + ' eligibility')
            require(row['tool_call_count'] == (calls if first else 0)
                    and row['tool_error_count'] == (errors if first else 0)
                    and row['has_error'] is (first and errors > 0)
                    and row['distinct_tools_used'] == ([tool] if first else [])
                    and row['max_consecutive_identical_tool_calls'] == (run if first else 0)
                    and row['has_tool_loop'] is (first and run >= 3), name + ' tool metrics')
    check_traces(cases)


if __name__ == '__main__':
    verify(json.loads(Path(sys.argv[1]).read_bytes()))
    print('Verified 6 sessions, 9 turn rows, both traces and both allowlist cases.')
