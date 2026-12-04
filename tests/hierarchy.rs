use ae_ecs::{Entity, World};

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Local(f32);

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Global(f32);

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Tag;

fn world() -> World {
    let mut world = World::new_custom::<1, 4>();
    world.register::<Local>();
    world.register::<Global>();
    world.register::<Tag>();
    world
}

fn sum(parent: Option<&Global>, local: &Local, global: &mut Global) {
    global.0 = parent.map_or(0.0, |p| p.0) + local.0;
}

fn children(view: &ae_ecs::WorldView<'_>, e: Entity) -> Vec<Entity> {
    view.children(e).collect()
}

#[test]
fn parent_children_and_order() {
    let mut world = world();
    let mut view = world.view(0);
    let root = view.spawn((Local(1.0), Global::default()));
    let a = view.spawn_child(root, (Local(2.0), Global::default()));
    let b = view.spawn_child(root, (Local(3.0), Global::default()));
    let c = view.spawn_child(a, (Local(4.0), Global::default()));

    assert_eq!(view.parent(root), None);
    assert_eq!(view.parent(a), Some(root));
    assert_eq!(view.parent(c), Some(a));
    assert_eq!(children(&view, root), vec![a, b]);
    assert_eq!(view.child_count(root), 2);
    assert_eq!(view.store().hierarchy_len(), 4);
    // Parenting never changes archetypes.
    assert_eq!(
        view.location(root).unwrap().archetype,
        view.location(c).unwrap().archetype
    );
    assert_eq!(view.store().archetype_count(), 1);

    // Reparent c under b: a is left childless but keeps its parent.
    view.set_parent(c, b);
    assert_eq!(children(&view, a), vec![]);
    assert_eq!(children(&view, b), vec![c]);
    assert_eq!(view.parent(a), Some(root));

    // Detaching a leaf takes it out of the hierarchy.
    assert!(view.remove_parent(a));
    assert!(!view.remove_parent(a));
    assert_eq!(view.parent(a), None);
    assert_eq!(view.store().hierarchy_len(), 3);

    // Detaching a subtree root keeps it as a new root.
    assert!(view.remove_parent(b));
    assert_eq!(children(&view, b), vec![c]);
    // root lost its last child and dropped out too.
    assert_eq!(view.store().hierarchy_len(), 2);
    assert_eq!(children(&view, root), vec![]);
}

#[test]
#[should_panic(expected = "cycle")]
fn cycles_are_rejected() {
    let mut world = world();
    let mut view = world.view(0);
    let a = view.spawn((Tag,));
    let b = view.spawn_child(a, (Tag,));
    let c = view.spawn_child(b, (Tag,));
    view.set_parent(a, c);
}

#[test]
#[should_panic(expected = "own parent")]
fn self_parent_is_rejected() {
    let mut world = world();
    let mut view = world.view(0);
    let a = view.spawn((Tag,));
    view.set_parent(a, a);
}

#[test]
fn despawn_cascades_to_descendants() {
    let mut world = world();
    let mut view = world.view(0);
    let root = view.spawn((Tag,));
    let a = view.spawn_child(root, (Local(1.0),));
    let b = view.spawn_child(a, (Global(1.0),));
    let other = view.spawn_child(root, (Tag,));

    assert!(view.despawn(a));
    assert!(!view.is_alive(a));
    assert!(!view.is_alive(b));
    assert!(view.is_alive(other));
    assert_eq!(children(&view, root), vec![other]);
    assert_eq!(view.store().hierarchy_len(), 2);

    // A reused index does not inherit the old links.
    let fresh = view.spawn((Tag,));
    assert!(fresh.index() == a.index() || fresh.index() == b.index());
    assert_eq!(view.parent(fresh), None);
    assert_eq!(view.parent(b), None);

    assert!(view.despawn(root));
    assert!(!view.is_alive(other));
    assert_eq!(view.store().hierarchy_len(), 0);
    assert_eq!(view.entity_count(), 1);
}

#[test]
fn despawn_archetype_cascades() {
    let mut world = world();
    let mut view = world.view(0);
    let root = view.spawn((Tag,));
    let child = view.spawn_child(root, (Local(1.0),));
    let unrelated = view.spawn((Tag,));
    let archetype = view.location(root).unwrap().archetype;
    assert_eq!(view.despawn_archetype(archetype), 2);
    assert!(!view.is_alive(child));
    assert!(!view.is_alive(unrelated));
    assert_eq!(view.entity_count(), 0);
    assert_eq!(view.store().hierarchy_len(), 0);
}

#[test]
fn clear_resets_hierarchy() {
    let mut world = world();
    let mut view = world.view(0);
    let root = view.spawn((Tag,));
    view.spawn_child(root, (Tag,));
    view.clear();
    assert_eq!(view.store().hierarchy_len(), 0);
    let fresh = view.spawn((Tag,));
    assert_eq!(view.child_count(fresh), 0);
}

/// Reference result: walk up the parent chain for every entity.
fn expected(view: &ae_ecs::WorldView<'_>, e: Entity) -> f32 {
    let mut total = 0.0;
    let mut cur = Some(e);
    while let Some(entity) = cur {
        total += view.get::<Local>(entity).unwrap().0;
        cur = view.parent(entity);
    }
    total
}

/// `roots` trees, each with `fanout` children per node down to `depth`
/// levels below the root. Returns every entity.
fn forest(view: &mut ae_ecs::WorldView<'_>, roots: usize, fanout: usize, depth: usize) -> Vec<Entity> {
    let mut all = Vec::new();
    for r in 0..roots {
        let root = view.spawn((Local(r as f32), Global::default()));
        all.push(root);
        let mut level = vec![root];
        for d in 0..depth {
            let mut next = Vec::new();
            for &parent in &level {
                for i in 0..fanout {
                    let local = Local((d * 10 + i) as f32 + 0.5);
                    // Mix archetypes in so lookups cross them.
                    let child = if i % 2 == 0 {
                        view.spawn_child(parent, (local, Global::default()))
                    } else {
                        view.spawn_child(parent, (local, Global::default(), Tag))
                    };
                    next.push(child);
                }
            }
            all.extend(&next);
            level = next;
        }
    }
    all
}

#[test]
fn propagate_matches_parent_chain() {
    let mut world = world();
    let mut view = world.view(0);
    let all = forest(&mut view, 5, 3, 3);
    view.propagate::<Local, Global, _>(sum);
    for &e in &all {
        assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "{e:?}");
    }

    // Move a subtree across depths and propagate again.
    let deep = all[all.len() - 1];
    let moved = all[2];
    view.set_parent(moved, all[0]);
    let other_root = all
        .iter()
        .copied()
        .find(|&e| view.parent(e).is_none() && e != all[0])
        .unwrap();
    view.set_parent(all[1], other_root);
    view.remove_parent(view.parent(deep).unwrap());
    view.propagate::<Local, Global, _>(sum);
    for &e in &all {
        assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "{e:?}");
    }
}

#[test]
fn propagate_skips_members_without_both_components() {
    let mut world = world();
    let mut view = world.view(0);
    let root = view.spawn((Local(1.0), Global::default()));
    let gap = view.spawn_child(root, (Local(2.0),));
    let below = view.spawn_child(gap, (Local(3.0), Global::default()));
    view.propagate::<Local, Global, _>(sum);
    assert_eq!(view.get::<Global>(root).unwrap().0, 1.0);
    // `gap` has no Global, so `below` sees no parent value.
    assert_eq!(view.get::<Global>(below).unwrap().0, 3.0);
}

#[test]
fn propagate_par_matches_serial() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let mut world = world();
    let mut view = world.view(0);
    let all = forest(&mut view, 400, 3, 3);
    view.propagate_par::<Local, Global, _>(&pool, sum);
    for &e in &all {
        assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "{e:?}");
    }
}

/// Many archetypes beside a large one make the per-page address table
/// sparse; members without `Global` and loose rows are skipped.
#[test]
fn propagate_across_sparse_archetypes() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let mut world = world();
    let mut view = world.view(0);
    // Archetypes with only one of the components, or neither: each makes
    // the dense table one stride of pages larger.
    view.spawn((Local(100.0),));
    view.spawn((Local(100.0), Tag));
    view.spawn((Global(100.0),));
    view.spawn((Global(100.0), Tag));
    view.spawn((Tag,));
    let all = forest(&mut view, 100, 3, 2);
    // A leaf without `Global` is visited but has nothing to write.
    let bare = view.spawn_child(all[0], (Local(7.0),));
    for parallel in [false, true] {
        for &e in &all {
            view.insert(e, Global(-1.0));
        }
        if parallel {
            view.propagate_par::<Local, Global, _>(&pool, sum);
        } else {
            view.propagate::<Local, Global, _>(sum);
        }
        for &e in &all {
            assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "{e:?}");
        }
        assert_eq!(view.get::<Global>(bare), None);
    }
}

#[test]
fn deferred_parenting() {
    let mut world = world();
    let query = world.create_query::<&Local>();
    let mut view = world.view(0);
    let root = view.spawn((Local(0.0), Global::default()));
    let kids: Vec<_> = (1..=3)
        .map(|i| view.spawn((Local(i as f32), Global::default())))
        .collect();
    view.each(&query, |entity, _, deferred| {
        if entity != root {
            deferred.set_parent(entity, root);
        }
    });
    assert_eq!(children(&view, root), kids);
    view.each(&query, |entity, _, deferred| {
        if entity == kids[1] {
            deferred.remove_parent(entity);
        }
    });
    assert_eq!(children(&view, root), vec![kids[0], kids[2]]);
}

#[test]
fn random_edits_keep_propagation_correct() {
    let mut world = world();
    let mut view = world.view(0);
    let mut all = forest(&mut view, 6, 3, 3);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    // Rounds of a few edits between propagations exercise both the in-place
    // per-tree rewrite and the full rebuild.
    for round in 0..200 {
        for _ in 0..1 + next(3) {
            let child = all[next(all.len())];
            let parent = all[next(all.len())];
            match next(10) {
                0 => {
                    view.remove_parent(child);
                }
                1 if round % 7 == 0 => {
                    view.despawn(child);
                    all.retain(|&e| view.is_alive(e));
                    if all.len() < 2 {
                        return;
                    }
                }
                _ => {
                    // Skip moves that would create a cycle.
                    let mut ancestor = Some(parent);
                    while let Some(a) = ancestor {
                        if a == child {
                            break;
                        }
                        ancestor = view.parent(a);
                    }
                    if ancestor.is_none() {
                        view.set_parent(child, parent);
                    }
                }
            }
        }
        if round % 2 == 0 {
            view.propagate::<Local, Global, _>(sum);
        } else {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
            view.propagate_par::<Local, Global, _>(&pool, sum);
        }
        for &e in &all {
            assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "round {round}");
        }
    }
}

#[test]
fn moves_within_a_tree() {
    let mut world = world();
    let mut view = world.view(0);
    // Trees of 1 + 3 + 9 + 27; per tree: base, level 1 at +1.., level 2 at +4...
    let all = forest(&mut view, 3, 3, 3);
    view.propagate::<Local, Global, _>(sum);
    for round in 0..20 {
        for tree in 0..3 {
            let base = tree * 40;
            // Toggle a level-1 subtree between the root and a level-2 node on
            // another branch, and swap a leaf between two level-2 parents.
            let (sub, home, away) = (all[base + 1], all[base], all[base + 4 + 3]);
            view.set_parent(sub, if round % 2 == 0 { away } else { home });
            let leaf = all[base + 13 + 20];
            view.set_parent(leaf, all[base + 4 + 3 * (round % 3) + 2]);
        }
        view.propagate::<Local, Global, _>(sum);
        for &e in &all {
            assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e), "round {round}");
        }
    }
}

#[test]
fn entities_outside_the_hierarchy_are_roots() {
    let mut world = world();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let mut view = world.view(0);
    let loose: Vec<_> = (0..5000)
        .map(|i| view.spawn((Local(i as f32), Global::default())))
        .collect();
    let all = forest(&mut view, 100, 3, 3);
    view.propagate_par::<Local, Global, _>(&pool, sum);
    for &e in loose.iter().chain(&all) {
        assert_eq!(view.get::<Global>(e).unwrap().0, expected(&view, e));
    }
    // A detached leaf drops out of the hierarchy and becomes loose.
    let leaf = all[39];
    view.remove_parent(leaf);
    view.propagate::<Local, Global, _>(sum);
    assert_eq!(view.get::<Global>(leaf).unwrap().0, view.get::<Local>(leaf).unwrap().0);
}

mod streaming {
    use super::*;
    use ae_ecs::{ArchetypeId, Component, Segment};

    /// Stream source rows `0..rows` of `archetype` (Local and Global) into
    /// the destination's matching archetype, ids included.
    fn copy_rows(src: &[Segment], dst: &mut World, rows: usize) {
        let mut writer = dst.view(0);
        let target = writer.find_or_create_archetype(&[Local::ID, Global::ID]);
        let reservation = writer.reserve(target, rows);
        let target_segments = reservation.segments().to_vec();
        let mut row = 0;
        for segment in &target_segments {
            for k in 0..segment.rows {
                let source = src
                    .iter()
                    .find(|s| s.first_row <= row && row < s.first_row + s.rows)
                    .unwrap();
                let at = row - source.first_row;
                let mut spans = vec![(source.entities, segment.entities, 8)];
                for id in [Local::ID, Global::ID] {
                    spans.push((source.column(id).unwrap(), segment.column(id).unwrap(), 4));
                }
                for (from, to, size) in spans {
                    unsafe {
                        std::ptr::copy_nonoverlapping(from.as_ptr().add(at * size), to.as_ptr().add(k * size), size)
                    };
                }
                row += 1;
            }
        }
        unsafe { reservation.commit() };
    }

    /// Every row's entity and parent, read a segment at a time.
    fn parent_column(view: &ae_ecs::ReadView<'_>, archetype: ArchetypeId) -> (Vec<Entity>, Vec<Entity>) {
        let (mut children, mut parents) = (Vec::new(), Vec::new());
        for segment in view.segments(archetype, &[]) {
            let entities =
                unsafe { std::slice::from_raw_parts(segment.entities.as_ptr() as *const Entity, segment.rows) };
            children.extend_from_slice(entities);
            let start = parents.len();
            parents.resize(start + segment.rows, Entity::NULL);
            view.parents_of_rows(archetype, segment.first_row, &mut parents[start..]);
        }
        (children, parents)
    }

    /// A forest in 4-row pages, with moves so that some parents sit in
    /// later rows than their children.
    fn source() -> (World, Vec<Entity>) {
        let mut world = world();
        let mut view = world.view(0);
        let all = forest(&mut view, 4, 3, 2);
        let last = *all.last().unwrap();
        view.set_parent(all[2], last);
        view.set_parent(all[5], all[1]);
        view.remove_parent(all[8]);
        (world, all)
    }

    fn propagated(world: &mut World, all: &[Entity]) -> Vec<f32> {
        let mut view = world.view(0);
        view.propagate::<Local, Global, _>(sum);
        all.iter().map(|&e| view.get::<Global>(e).unwrap().0).collect()
    }

    #[test]
    fn a_hierarchy_streams_as_a_parent_column() {
        let (mut src, all) = source();
        let mut dst = World::new_custom::<1, 16>();
        dst.register::<Local>();
        dst.register::<Global>();
        dst.register::<Tag>();
        let (children, parents) = {
            let reader = src.read(0);
            let archetype = reader.find_archetype(&[Local::ID, Global::ID]).unwrap();
            let segments = reader.segments(archetype, &[Local::ID, Global::ID]);
            copy_rows(&segments, &mut dst, reader.archetype(archetype).len());
            parent_column(&reader, archetype)
        };
        let members = parents.iter().filter(|p| !p.is_null()).count();
        assert_eq!(dst.view(0).set_parents(&children, &parents), members);

        let (s, d) = (src.read(0), dst.read(0));
        for &e in &all {
            assert_eq!(d.parent(e), s.parent(e), "{e:?}");
            let mut a: Vec<Entity> = d.children(e).collect();
            let mut b: Vec<Entity> = s.children(e).collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "{e:?}");
        }
        assert_eq!(d.store().hierarchy_len(), s.store().hierarchy_len());
        drop((s, d));
        assert_eq!(propagated(&mut dst, &all), propagated(&mut src, &all));
    }

    /// Pairs in the source's depth-first order give every parent its
    /// children in the source's order.
    #[test]
    fn pairs_in_source_order_keep_child_order() {
        let (src, all) = source();
        let mut dst = World::new_custom::<1, 16>();
        dst.register::<Local>();
        dst.register::<Global>();
        dst.register::<Tag>();
        let reader = src.read(0);
        let archetype = reader.find_archetype(&[Local::ID, Global::ID]).unwrap();
        let segments = reader.segments(archetype, &[Local::ID, Global::ID]);
        copy_rows(&segments, &mut dst, reader.archetype(archetype).len());
        let (mut children, mut parents) = (Vec::new(), Vec::new());
        let mut stack: Vec<Entity> = all
            .iter()
            .rev()
            .copied()
            .filter(|&e| reader.parent(e).is_none())
            .collect();
        while let Some(e) = stack.pop() {
            let kids: Vec<Entity> = reader.children(e).collect();
            for &kid in &kids {
                children.push(kid);
                parents.push(e);
            }
            stack.extend(kids.iter().rev());
        }
        dst.view(0).set_parents(&children, &parents);
        let view = dst.read(0);
        for &e in &all {
            assert_eq!(
                view.children(e).collect::<Vec<_>>(),
                reader.children(e).collect::<Vec<_>>(),
                "{e:?}"
            );
        }
    }

    /// Streaming only some rows: pairs whose child or parent was not
    /// streamed are skipped.
    #[test]
    fn pairs_with_an_entity_not_streamed_are_skipped() {
        let (src, all) = source();
        let mut dst = World::new_custom::<1, 16>();
        dst.register::<Local>();
        dst.register::<Global>();
        dst.register::<Tag>();
        let reader = src.read(0);
        let archetype = reader.find_archetype(&[Local::ID, Global::ID]).unwrap();
        let segments = reader.segments(archetype, &[Local::ID, Global::ID]);
        let streamed = reader.archetype(archetype).len() / 2;
        copy_rows(&segments, &mut dst, streamed);
        let (children, parents) = parent_column(&reader, archetype);
        let alive = |e: Entity| (0..streamed).any(|row| reader.archetype(archetype).entity(row) == e);
        let expected = children
            .iter()
            .zip(&parents)
            .filter(|(c, p)| !p.is_null() && alive(**c) && alive(**p))
            .count();
        assert!(expected > 0 && expected < parents.iter().filter(|p| !p.is_null()).count());
        assert_eq!(dst.view(0).set_parents(&children, &parents), expected);
        let view = dst.read(0);
        for &e in all.iter().filter(|&&e| alive(e)) {
            let parent = reader.parent(e).filter(|&p| alive(p));
            assert_eq!(view.parent(e), parent, "{e:?}");
        }
    }

    #[test]
    fn rows_outside_the_hierarchy_have_no_parent() {
        let mut world = world();
        let mut view = world.view(0);
        let a = view.spawn((Local(1.0), Global::default()));
        let b = view.spawn((Local(2.0), Global::default()));
        let archetype = view.find_archetype(&[Local::ID, Global::ID]).unwrap();
        let mut out = [a; 2];
        view.parents_of_rows(archetype, 0, &mut out);
        assert_eq!(out, [Entity::NULL; 2]);
        view.set_parent(b, a);
        view.parents_of_rows(archetype, 0, &mut out);
        assert_eq!(out, [Entity::NULL, a]);
    }

    #[test]
    #[should_panic(expected = "cycle")]
    fn a_cycle_in_the_pairs_panics() {
        let mut world = world();
        let mut view = world.view(0);
        let a = view.spawn((Tag,));
        let b = view.spawn((Tag,));
        view.set_parents(&[a, b], &[b, a]);
    }
}
