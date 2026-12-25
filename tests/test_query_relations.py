"""只读关系查询（related / citing / overruled_by）离线测试：fake 图后端，不触网。"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from fd_legal_kg.query import EdgeRecord, LegalKGQuery, NodeRecord

T0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2021, 6, 1, tzinfo=timezone.utc)
T2 = datetime(2023, 1, 1, tzinfo=timezone.utc)
T3 = datetime(2025, 1, 1, tzinfo=timezone.utc)


class FakeBackend:
    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges

    async def get_nodes_by_name(self, name, group_ids):
        return [n for n in self.nodes if n.name == name and n.group_id in group_ids]

    async def get_nodes_by_uuids(self, uuids, group_ids):
        return [n for n in self.nodes if n.uuid in uuids and n.group_id in group_ids]

    async def get_edges_touching_nodes(self, uuids, group_ids):
        group_of = {n.uuid: n.group_id for n in self.nodes}
        return [e for e in self.edges
                if (e.source_node_uuid in uuids or e.target_node_uuid in uuids)
                and group_of.get(e.source_node_uuid) in group_ids
                and group_of.get(e.target_node_uuid) in group_ids]

    async def search_edges(self, query, group_ids, limit):
        return [e for e in self.edges if query.lower() in e.fact.lower()][:limit]


def _graph():
    nodes = [
        NodeRecord(uuid='A', name='刑法', group_id='pilot'),
        NodeRecord(uuid='B', name='故意伤害罪', group_id='pilot'),
        NodeRecord(uuid='C', name='指导案例24号', group_id='pilot'),
        NodeRecord(uuid='D', name='新规', group_id='pilot'),
    ]
    edges = [
        EdgeRecord(uuid='e1', fact='故意伤害罪规定于刑法', name='规定于',
                   source_node_uuid='B', target_node_uuid='A', episodes=['ep1'], valid_at=T0),
        EdgeRecord(uuid='e2', fact='指导案例24号适用故意伤害罪', name='适用',
                   source_node_uuid='C', target_node_uuid='B', episodes=['ep2'],
                   valid_at=T1, invalid_at=T2),
        EdgeRecord(uuid='e3', fact='指导案例24号依据刑法', name='依据',
                   source_node_uuid='C', target_node_uuid='A', episodes=['ep3'], valid_at=T0),
        EdgeRecord(uuid='e4', fact='新规取代刑法旧条文', name='取代',
                   source_node_uuid='D', target_node_uuid='A', episodes=['ep4'], valid_at=T1),
        EdgeRecord(uuid='e5', fact='指导案例24号认定故意伤害罪', name='认定',
                   source_node_uuid='C', target_node_uuid='B', episodes=['ep5'],
                   valid_at=T0, invalid_at=T3),
    ]
    return FakeBackend(nodes, edges)


def _q():
    corpus = {
        'gc:24': {'episode_id': 'gc:24', 'source_db': 'law_db', 'stable_id': '24'},
        'law:1': {'episode_id': 'law:1', 'source_db': 'law_db', 'stable_id': '1'},
    }
    prov = {'ep2': corpus['gc:24'], 'ep4': corpus['law:1']}
    return LegalKGQuery(_graph(), provenance_index=prov)


async def test_related_returns_both_directions():
    q = _q()
    facts = await q.related('故意伤害罪')
    assert [f.fact for f in facts] == [
        '故意伤害罪规定于刑法', '指导案例24号适用故意伤害罪', '指导案例24号认定故意伤害罪',
    ]
    assert [f.relation for f in facts] == ['规定于', '适用', '认定']


async def test_related_as_of_filters_invalid_edges():
    q = _q()
    # T3：e2 已在 T2 失效，e5 在 T3 失效 → 只剩 e1
    facts = await q.related('故意伤害罪', as_of=T3)
    assert [f.fact for f in facts] == ['故意伤害罪规定于刑法']
    # T1：e2 刚生效
    facts_t1 = await q.related('故意伤害罪', as_of=T1)
    assert [f.fact for f in facts_t1] == [
        '故意伤害罪规定于刑法', '指导案例24号适用故意伤害罪', '指导案例24号认定故意伤害罪',
    ]


async def test_related_limit_and_validation():
    q = _q()
    assert len(await q.related('故意伤害罪', limit=1)) == 1
    assert await q.related('查无此实体') == []
    with pytest.raises(ValueError):
        await q.related('故意伤害罪', limit=0)


async def test_citing_means_entity_is_cited_object_with_citation_semantics():
    q = _q()
    # 故意伤害罪：只有 e2（适用，且 target=B）算被引用；e1 规定于、e5 认定 都不算
    cited = await q.citing('故意伤害罪')
    assert [f.fact for f in cited] == ['指导案例24号适用故意伤害罪']
    assert cited[0].subject == '指导案例24号' and cited[0].object == '故意伤害罪'
    assert cited[0].provenance == [{'episode_id': 'gc:24', 'source_db': 'law_db', 'stable_id': '24'}]
    # 刑法：e3（依据，target=A）算被引用；e4 取代不算；e1 规定于不算
    cited_law = await q.citing('刑法')
    assert [f.fact for f in cited_law] == ['指导案例24号依据刑法']
    assert await q.citing('查无此实体') == []


async def test_citing_as_of_filters_expired_citation():
    q = _q()
    assert await q.citing('故意伤害罪', as_of=T3) == []


async def test_overruled_by_finds_keyword_and_invalidated_edges():
    q = _q()
    # 故意伤害罪：e2（invalid_at）、e5（invalid_at）都是已失效事实
    over_b = await q.overruled_by('故意伤害罪')
    assert [f.fact for f in over_b] == ['指导案例24号适用故意伤害罪', '指导案例24号认定故意伤害罪']
    assert over_b[0].validity_window()['invalid_at'] == T2
    # 刑法：e4 关系名「取代」命中推翻语义（即使边本身未标失效）
    over_a = await q.overruled_by('刑法')
    assert [f.fact for f in over_a] == ['新规取代刑法旧条文']
    assert over_a[0].provenance[0]['stable_id'] == '1'
    assert await q.overruled_by('查无此实体') == []
    assert len(await q.overruled_by('故意伤害罪', limit=1)) == 1