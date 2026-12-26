//! Component registration, archetype signatures, and bundles.
//!
//! Components are registered up front. Each one has a name (the bare struct
//! name by default) and a stable [`ComponentId`]: the FNV-1a 64 hash of that
//! name, the same as AssembleEngine's `ae_abi::name_id`, unless overridden. The
//! same component therefore has the same id in every world, so a sim world and
//! a render world can match archetypes by id alone.
//!
//! A zero-sized component is a *tag*: it is kept as one bit per row beside the
//! archetype, not in its signature (see [`ComponentInfo::is_tag`]). With
//! [`Component::FRAGMENTING`] it is an ordinary component without bytes
//! instead: in the signature, so rows with and without it sit in different
//! archetypes.

use std::alloc::Layout;
use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem;
use std::ptr;

use crate::entity::Entity;
use crate::store::{Archetype, Store};

/// FNV-1a 64 of `name`: the default [`ComponentId`] of a component.
pub const fn name_id(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Marker trait for values that can be stored in an archetype column.
///
/// Implement it with `#[ae_ecs::component]`, which sets the name to the bare
/// type name and takes optional `name = "..."`, `id = N`, `views = MASK` and
/// `fragmenting = true` arguments. Rows per page are the world's, the same for every column.
pub trait Component: Send + Sync + 'static {
    /// Name the component is registered under.
    const NAME: &'static str;
    /// Stable id; by default the FNV-1a 64 hash of [`Self::NAME`].
    const ID: ComponentId = ComponentId::of_name(Self::NAME);
    /// Opaque views bitmask. ae_ecs gives the bits no meaning.
    const VIEWS: u32 = 0;
    /// For a zero-sized component: whether it is part of the archetype
    /// signature, like a component with bytes, rather than a bit per row.
    ///
    /// Queries for a fragmenting tag then select whole archetypes and never
    /// look at rows without it, but adding or removing it moves the entity,
    /// and every combination of such tags in use is an archetype with pages
    /// of its own. Components with bytes are always in the signature and must
    /// leave this `false`.
    const FRAGMENTING: bool = false;
}

/// Whether `T` is a tag kept as a bit per row, as [`ComponentInfo::is_tag`]:
/// known at compile time, so typed calls pay nothing for the choice.
pub(crate) const fn is_bit_tag<T: Component>() -> bool {
    mem::size_of::<T>() == 0 && !T::FRAGMENTING
}

/// A component's stable id, the same in every world that registers it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct ComponentId(pub(crate) u64);

impl ComponentId {
    /// The default id of a component named `name`.
    pub const fn of_name(name: &str) -> Self {
        Self(name_id(name))
    }

    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Debug for ComponentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ComponentId({:#018x})", self.0)
    }
}

/// Describes a component registered at runtime by name and layout.
///
/// Runtime components have no Rust type and no destructor. They are reached
/// through untyped APIs: ids, segments and the bulk write path.
#[derive(Clone, Debug)]
pub struct ComponentDesc {
    pub name: String,
    /// Stable id; `None` hashes the name.
    pub id: Option<ComponentId>,
    pub layout: Layout,
    pub views: u32,
    /// See [`Component::FRAGMENTING`].
    pub fragmenting: bool,
}

impl ComponentDesc {
    pub fn new(name: impl Into<String>, layout: Layout) -> Self {
        Self {
            name: name.into(),
            id: None,
            layout,
            views: 0,
            fragmenting: false,
        }
    }

    pub fn id(mut self, id: ComponentId) -> Self {
        self.id = Some(id);
        self
    }

    pub fn views(mut self, views: u32) -> Self {
        self.views = views;
        self
    }

    /// See [`Component::FRAGMENTING`].
    pub fn fragmenting(mut self, fragmenting: bool) -> Self {
        self.fragmenting = fragmenting;
        self
    }
}

#[derive(Clone, Debug)]
pub struct ComponentInfo {
    pub id: ComponentId,
    /// The Rust type, or `None` for a runtime component.
    pub type_id: Option<TypeId>,
    pub name: Box<str>,
    pub layout: Layout,
    pub views: u32,
    /// See [`Component::FRAGMENTING`].
    pub fragmenting: bool,
    pub(crate) drop_fn: Option<unsafe fn(*mut u8)>,
}

impl ComponentInfo {
    /// Whether values can be copied as raw bytes: the component has no
    /// destructor.
    pub fn is_plain_data(&self) -> bool {
        self.drop_fn.is_none()
    }

    /// Whether the component is a tag kept as bits: it is zero-sized, so it
    /// carries no value and is stored as one bit per row in bitset pages of
    /// the world's rows per page. Such a tag is in no archetype signature;
    /// adding or removing it never moves the entity.
    ///
    /// `false` for a fragmenting tag ([`Component::FRAGMENTING`]): it is in
    /// signatures and has a column (of no bytes) like any other component.
    pub fn is_tag(&self) -> bool {
        self.layout.size() == 0 && !self.fragmenting
    }
}

/// An owned component value that can be passed through a runtime-ID API.
pub struct ComponentValue(Box<dyn ErasedComponent>);

impl ComponentValue {
    pub fn new<T: Component>(value: T) -> Self {
        Self(Box::new(value))
    }

    pub fn type_id(&self) -> TypeId {
        self.0.component_type()
    }

    pub(crate) fn id(&self, registry: &ComponentRegistry) -> ComponentId {
        self.0.id(registry)
    }

    pub(crate) fn write(self, archetype: &mut Archetype, row: usize) {
        self.0.write(archetype, row);
    }

    pub(crate) fn insert(self, store: &mut Store, registry: &ComponentRegistry, entity: Entity) {
        self.0.insert(store, registry, entity);
    }

    pub(crate) fn assert_type(&self, id: ComponentId, registry: &ComponentRegistry) {
        let info = registry.info(id);
        assert_eq!(
            Some(self.type_id()),
            info.type_id,
            "component value type does not match `{}`",
            info.name
        );
    }
}

trait ErasedComponent: Send + Sync {
    fn component_type(&self) -> TypeId;
    fn id(&self, registry: &ComponentRegistry) -> ComponentId;
    fn write(self: Box<Self>, archetype: &mut Archetype, row: usize);
    fn insert(self: Box<Self>, store: &mut Store, registry: &ComponentRegistry, entity: Entity);
}

impl<T: Component> ErasedComponent for T {
    fn component_type(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn id(&self, registry: &ComponentRegistry) -> ComponentId {
        registry.expect_id::<T>()
    }

    fn write(self: Box<Self>, archetype: &mut Archetype, row: usize) {
        // A bit tag has no column: the store sets its bit.
        if !is_bit_tag::<T>() {
            archetype.write_component(row, *self);
        }
    }

    fn insert(self: Box<Self>, store: &mut Store, registry: &ComponentRegistry, entity: Entity) {
        store.insert_component(registry, entity, *self);
    }
}

/// A sorted, duplicate-free set of component ids.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct Signature(pub(crate) Vec<ComponentId>);

impl Signature {
    pub fn ids(&self) -> &[ComponentId] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, id: ComponentId) -> bool {
        self.0.binary_search(&id).is_ok()
    }

    /// Sort `ids` into a signature.
    ///
    /// # Panics
    ///
    /// Panics if an id appears twice.
    pub fn from_ids(mut ids: Vec<ComponentId>) -> Self {
        ids.sort_unstable();
        let before = ids.len();
        ids.dedup();
        assert_eq!(
            before,
            ids.len(),
            "a bundle/query must not contain the same component twice"
        );
        Self(ids)
    }
}

/// Fx-style hasher for maps keyed by component ids or `TypeId`s: both are
/// already well-mixed hashes from trusted code, so SipHash's flooding
/// resistance only costs time on hot paths such as archetype transitions.
#[derive(Default, Clone, Copy)]
pub(crate) struct IdHasher(u64);

impl Hasher for IdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

/// A `HashMap` keyed by component ids or `TypeId`s, hashed with [`IdHasher`].
pub(crate) type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

/// The components of a world: registered up front, looked up by type, id or
/// name.
#[derive(Default)]
pub struct ComponentRegistry {
    infos: Vec<ComponentInfo>,
    by_id: IdMap<ComponentId, usize>,
    by_type: IdMap<TypeId, ComponentId>,
    by_name: HashMap<Box<str>, ComponentId>,
    /// `(component, shadow)` pairs: see [`ComponentRegistry::register_shadow`].
    shadows: Vec<(ComponentId, ComponentId)>,
}

/// What [`ComponentRegistry::insert`] did.
pub(crate) enum Registered {
    New,
    Existing,
    /// A runtime component of the same name and layout gained this Rust type.
    AttachedType,
}

impl ComponentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `T`. Registering it again returns the same id.
    ///
    /// # Panics
    ///
    /// Panics if another component already uses `T`'s name or id.
    pub fn register<T: Component>(&mut self) -> ComponentId {
        self.register_typed::<T>().0
    }

    pub(crate) fn register_typed<T: Component>(&mut self) -> (ComponentId, Registered) {
        if let Some(id) = self.by_type.get(&TypeId::of::<T>()) {
            return (*id, Registered::Existing);
        }
        assert!(
            mem::size_of::<T>() != 0 || !mem::needs_drop::<T>(),
            "tag `{}` (a zero-sized component) cannot have a destructor",
            T::NAME
        );
        unsafe fn drop_ptr<T>(ptr: *mut u8) {
            unsafe { std::ptr::drop_in_place(ptr as *mut T) };
        }
        let info = ComponentInfo {
            id: T::ID,
            type_id: Some(TypeId::of::<T>()),
            name: T::NAME.into(),
            layout: Layout::new::<T>(),
            views: T::VIEWS,
            fragmenting: T::FRAGMENTING,
            drop_fn: if mem::needs_drop::<T>() {
                Some(drop_ptr::<T> as unsafe fn(*mut u8))
            } else {
                None
            },
        };
        let registered = self.insert(info);
        (T::ID, registered)
    }

    /// Register a component by name and layout, with no Rust type.
    ///
    /// Registering the same name, id and layout again returns the same id.
    ///
    /// # Panics
    ///
    /// Panics if the name or id is taken by a different component.
    pub fn register_dynamic(&mut self, desc: ComponentDesc) -> ComponentId {
        let id = desc.id.unwrap_or_else(|| ComponentId::of_name(&desc.name));
        self.insert(ComponentInfo {
            id,
            type_id: None,
            name: desc.name.into(),
            layout: desc.layout,
            views: desc.views,
            fragmenting: desc.fragmenting,
            drop_fn: None,
        });
        id
    }

    fn insert(&mut self, info: ComponentInfo) -> Registered {
        assert!(
            !info.fragmenting || info.layout.size() == 0,
            "component `{}` has bytes, so it is always in the archetype signature: `fragmenting` is for tags",
            info.name
        );
        if let Some(&index) = self.by_id.get(&info.id) {
            let existing = &mut self.infos[index];
            assert!(
                existing.name == info.name,
                "components `{}` and `{}` both have id {:#018x}; give one of them an explicit \
                 `id = ...`",
                existing.name,
                info.name,
                info.id.0
            );
            assert!(
                (existing.layout, existing.views, existing.fragmenting) == (info.layout, info.views, info.fragmenting),
                "component `{}` is registered twice with different layouts, views or `fragmenting`",
                info.name
            );
            return match (existing.type_id, info.type_id) {
                (Some(a), Some(b)) => {
                    assert!(a == b, "component `{}` is registered by two Rust types", info.name);
                    Registered::Existing
                }
                (None, Some(type_id)) => {
                    assert!(
                        info.drop_fn.is_none(),
                        "component `{}` was registered at runtime and its Rust type needs Drop",
                        info.name
                    );
                    existing.type_id = Some(type_id);
                    self.by_type.insert(type_id, info.id);
                    Registered::AttachedType
                }
                (_, None) => Registered::Existing,
            };
        }
        if let Some(other) = self.by_name.get(&info.name) {
            panic!(
                "component `{}` is registered twice, with ids {:#018x} and {:#018x}",
                info.name, other.0, info.id.0
            );
        }
        self.by_id.insert(info.id, self.infos.len());
        self.by_name.insert(info.name.clone(), info.id);
        if let Some(type_id) = info.type_id {
            self.by_type.insert(type_id, info.id);
        }
        self.infos.push(info);
        Registered::New
    }

    pub fn id_of<T: Component>(&self) -> Option<ComponentId> {
        self.by_type.get(&TypeId::of::<T>()).copied()
    }

    /// The id of `T`.
    ///
    /// # Panics
    ///
    /// Panics if `T` was never registered.
    #[inline]
    pub fn expect_id<T: Component>(&self) -> ComponentId {
        match self.by_type.get(&TypeId::of::<T>()) {
            Some(id) => *id,
            None => unregistered(T::NAME),
        }
    }

    pub fn id_for_type(&self, type_id: TypeId) -> Option<ComponentId> {
        self.by_type.get(&type_id).copied()
    }

    pub fn id_by_name(&self, name: &str) -> Option<ComponentId> {
        self.by_name.get(name).copied()
    }

    pub fn contains(&self, id: ComponentId) -> bool {
        self.by_id.contains_key(&id)
    }

    /// Pair `component` with `shadow`, a second column of the same layout
    /// that holds an earlier value of it (for example the previous tick's,
    /// for interpolation):
    ///
    /// * every archetype with `component` also has `shadow`, and none has
    ///   `shadow` without `component`;
    /// * adding `component` (spawn, insert, set) adds `shadow` with the same
    ///   bytes, and removing `component` removes both;
    /// * [`Store::snapshot_shadows`](crate::Store::snapshot_shadows) copies
    ///   every component into its shadow, page by page.
    ///
    /// Otherwise the shadow is an ordinary component: it can be read, queried
    /// and written (a teleport writes both).
    ///
    /// # Panics
    ///
    /// Panics if either is unregistered, they are the same component, their
    /// layouts differ, either has a destructor, or either is already in a
    /// pair.
    pub fn register_shadow(&mut self, component: ComponentId, shadow: ComponentId) {
        let (a, b) = (self.info(component), self.info(shadow));
        assert!(component != shadow, "component `{}` cannot be its own shadow", a.name);
        assert!(
            a.layout.size() != 0 && b.layout.size() != 0,
            "tags have no values to shadow: `{}` or `{}` is a tag",
            a.name,
            b.name
        );
        assert!(
            a.layout == b.layout,
            "shadow `{}` must have the layout of `{}`",
            b.name,
            a.name
        );
        assert!(
            a.is_plain_data() && b.is_plain_data(),
            "shadow pairs are plain data: `{}` or `{}` has a destructor",
            a.name,
            b.name
        );
        assert!(
            self.shadows
                .iter()
                .all(|&(c, s)| ![c, s].contains(&component) && ![c, s].contains(&shadow)),
            "`{}` or `{}` is already in a shadow pair",
            a.name,
            b.name
        );
        let at = self.shadows.partition_point(|&(c, _)| c < component);
        self.shadows.insert(at, (component, shadow));
    }

    /// The shadow paired with `component`.
    pub fn shadow_of(&self, component: ComponentId) -> Option<ComponentId> {
        self.shadows.iter().find(|p| p.0 == component).map(|p| p.1)
    }

    /// The component `shadow` is the shadow of.
    pub fn shadowed_by(&self, shadow: ComponentId) -> Option<ComponentId> {
        self.shadows.iter().find(|p| p.1 == shadow).map(|p| p.0)
    }

    /// Every `(component, shadow)` pair, ordered by component id.
    pub fn shadows(&self) -> &[(ComponentId, ComponentId)] {
        &self.shadows
    }

    /// `signature` with the shadow of each of its components added.
    ///
    /// # Panics
    ///
    /// Panics if it has a shadow without its component.
    pub(crate) fn with_shadows(&self, signature: Signature) -> Signature {
        if self.shadows.is_empty() {
            return signature;
        }
        let mut ids = signature.0;
        for &(component, shadow) in &self.shadows {
            let has = ids.binary_search(&component).is_ok();
            match ids.binary_search(&shadow) {
                Err(at) if has => ids.insert(at, shadow),
                Ok(_) if !has => panic!(
                    "shadow `{}` without its component `{}`",
                    self.info(shadow).name,
                    self.info(component).name
                ),
                _ => {}
            }
        }
        Signature(ids)
    }

    pub fn get(&self, id: ComponentId) -> Option<&ComponentInfo> {
        self.by_id.get(&id).map(|index| &self.infos[*index])
    }

    /// # Panics
    ///
    /// Panics if `id` was never registered.
    pub fn info(&self, id: ComponentId) -> &ComponentInfo {
        self.get(id)
            .unwrap_or_else(|| panic!("component {id:?} was never registered"))
    }

    pub fn type_id(&self, id: ComponentId) -> Option<TypeId> {
        self.info(id).type_id
    }

    /// Whether `id` is a tag kept as bits (see [`ComponentInfo::is_tag`]).
    ///
    /// # Panics
    ///
    /// Panics if `id` was never registered.
    #[inline]
    pub fn is_tag(&self, id: ComponentId) -> bool {
        self.info(id).is_tag()
    }

    /// Move the tags kept as bits out of `ids` (keeping both lists in their order) and
    /// return them.
    pub(crate) fn take_tags(&self, ids: &mut Vec<ComponentId>) -> Vec<ComponentId> {
        if !ids.iter().any(|id| self.is_tag(*id)) {
            return Vec::new();
        }
        let tags = ids.iter().copied().filter(|id| self.is_tag(*id)).collect();
        ids.retain(|id| !self.is_tag(*id));
        tags
    }

    /// Components whose views mask shares a bit with `mask`, in registration
    /// order. Tags kept as bits are left out: they have no column to stream.
    /// Fragmenting tags are listed, since a destination archetype needs them in
    /// its signature; their spans are empty.
    pub fn with_views(&self, mask: u32) -> Vec<ComponentId> {
        self.infos
            .iter()
            .filter(|info| info.views & mask != 0 && !info.is_tag())
            .map(|info| info.id)
            .collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ComponentInfo> {
        self.infos.iter()
    }

    pub fn len(&self) -> usize {
        self.infos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }
}

#[cold]
#[inline(never)]
fn unregistered(name: &str) -> ! {
    panic!("component `{name}` was never registered; register it up front with World::register")
}

/// A set of component values that can initialize a row.
///
/// Tuples up to eight components are supported.  A single component is written
/// as `(T,)`; `()` creates an empty entity.
///
/// # Safety
///
/// The collected ids must describe the components written, once each.
/// A successful write must initialize every declared component exactly once at
/// the supplied row. On unwind, the storage may discard partial values without
/// dropping them. Implementations must leave every other row unchanged.
pub unsafe trait Bundle: Send + 'static {
    /// Whether the bundle holds a tag kept as bits, so spawns look for tags
    /// only when there may be some.
    #[doc(hidden)]
    const HAS_TAGS: bool = false;

    /// Push the id of every component in the bundle. Panics if one was never
    /// registered.
    fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>);
    /// # Safety
    ///
    /// The archetype must match this bundle's signature and the row must be
    /// reserved for initialization.
    unsafe fn write(self, archetype: &mut Archetype, row: usize);

    /// Column positions of the bundle's components in `archetype`, in
    /// declaration order, so that bulk spawns look them up once rather than
    /// once per row. `None` (the default) makes bulk spawns call
    /// [`Bundle::write`] row by row.
    #[doc(hidden)]
    fn positions(_archetype: &Archetype) -> Option<BundlePositions> {
        None
    }

    /// Write the bundle into `row`, which is past the archetype's length but
    /// within its capacity, using `positions` from [`Bundle::positions`].
    /// Only called when `positions` returned `Some`, and must not panic.
    ///
    /// # Safety
    ///
    /// `positions` must come from [`Bundle::positions`] on this archetype, and
    /// `row` must be below its capacity.
    #[doc(hidden)]
    unsafe fn write_at(self, _archetype: &mut Archetype, _positions: &BundlePositions, _row: usize)
    where
        Self: Sized,
    {
        unreachable!("write_at without positions")
    }

    /// Addresses of `row` in each of the bundle's columns at `positions`, in
    /// declaration order. Rows after it on the same page follow at
    /// [`Bundle::write_ptrs`] offsets.
    ///
    /// # Safety
    ///
    /// As [`Bundle::write_at`].
    #[doc(hidden)]
    unsafe fn page_ptrs(_archetype: &Archetype, _positions: &BundlePositions, _row: usize) -> BundlePtrs {
        unreachable!("page_ptrs without positions")
    }

    /// Write the bundle `offset` rows past the addresses from
    /// [`Bundle::page_ptrs`].
    ///
    /// # Safety
    ///
    /// The row `offset` past the one `ptrs` came from must be reserved and
    /// on the same page.
    #[doc(hidden)]
    unsafe fn write_ptrs(self, _ptrs: &BundlePtrs, _offset: usize)
    where
        Self: Sized,
    {
        unreachable!("write_ptrs without positions")
    }
}

/// Column positions resolved by [`Bundle::positions`]: one per component, in
/// declaration order. Tuples hold at most eight.
#[doc(hidden)]
pub type BundlePositions = [usize; 8];

/// Column addresses of one row from [`Bundle::page_ptrs`].
#[doc(hidden)]
pub type BundlePtrs = [*mut u8; 8];

// SAFETY: The empty bundle declares and writes no components.
unsafe impl Bundle for () {
    fn component_ids(_registry: &ComponentRegistry, _out: &mut Vec<ComponentId>) {}

    unsafe fn write(self, _archetype: &mut Archetype, _row: usize) {}

    fn positions(_archetype: &Archetype) -> Option<BundlePositions> {
        Some([0; 8])
    }

    unsafe fn write_at(self, _archetype: &mut Archetype, _positions: &BundlePositions, _row: usize) {}

    unsafe fn page_ptrs(_archetype: &Archetype, _positions: &BundlePositions, _row: usize) -> BundlePtrs {
        [ptr::null_mut(); 8]
    }

    unsafe fn write_ptrs(self, _ptrs: &BundlePtrs, _offset: usize) {}
}

macro_rules! impl_bundle_tuple {
    ($($name:ident),+) => {
        // SAFETY: Each declared component is written once. Store rejects
        // duplicate types before reserving a row.
        unsafe impl<$($name: Component),+> Bundle for ($($name,)+) {
            const HAS_TAGS: bool = $(is_bit_tag::<$name>())||+;

            fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
                $(out.push(registry.expect_id::<$name>());)+
            }

            // Bit tags have no column: their values are not written, and
            // the store sets their bits.
            #[allow(non_snake_case)]
            unsafe fn write(self, archetype: &mut Archetype, row: usize) {
                let ($($name,)+) = self;
                $(
                    if !is_bit_tag::<$name>() {
                        archetype.write_component::<$name>(row, $name);
                    }
                )+
            }

            fn positions(archetype: &Archetype) -> Option<BundlePositions> {
                let mut positions = [0; 8];
                let mut slot = 0;
                $(
                    positions[slot] = if is_bit_tag::<$name>() {
                        usize::MAX
                    } else {
                        archetype.position_of::<$name>().unwrap_or_else(|| {
                            panic!("archetype does not contain `{}`", $name::NAME)
                        })
                    };
                    slot += 1;
                )+
                let _ = slot;
                Some(positions)
            }

            #[allow(non_snake_case)]
            #[inline(always)]
            unsafe fn write_at(self, archetype: &mut Archetype, positions: &BundlePositions, row: usize) {
                let ($($name,)+) = self;
                let mut slot = 0;
                $(
                    if !is_bit_tag::<$name>() {
                        unsafe {
                            archetype.write_component_unchecked::<$name>(positions[slot], row, $name);
                        }
                    }
                    slot += 1;
                )+
                let _ = slot;
            }

            #[inline(always)]
            unsafe fn page_ptrs(archetype: &Archetype, positions: &BundlePositions, row: usize) -> BundlePtrs {
                let mut ptrs = [ptr::null_mut(); 8];
                let mut slot = 0;
                $(
                    ptrs[slot] = if is_bit_tag::<$name>() {
                        ptr::NonNull::<$name>::dangling().as_ptr().cast()
                    } else {
                        unsafe { archetype.column_ptr_unchecked(positions[slot], row) }
                    };
                    slot += 1;
                )+
                let _ = slot;
                ptrs
            }

            #[allow(non_snake_case)]
            #[inline(always)]
            unsafe fn write_ptrs(self, ptrs: &BundlePtrs, offset: usize) {
                let ($($name,)+) = self;
                let mut slot = 0;
                $(
                    unsafe { ptr::write(ptrs[slot].cast::<$name>().add(offset), $name) };
                    slot += 1;
                )+
                let _ = slot;
            }
        }
    };
}

impl_bundle_tuple!(A);
impl_bundle_tuple!(A, B);
impl_bundle_tuple!(A, B, C);
impl_bundle_tuple!(A, B, C, D);
impl_bundle_tuple!(A, B, C, D, E);
impl_bundle_tuple!(A, B, C, D, E, F);
impl_bundle_tuple!(A, B, C, D, E, F, G);
impl_bundle_tuple!(A, B, C, D, E, F, G, H);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_id_matches_fnv1a_64() {
        assert_eq!(name_id(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(name_id("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(name_id("foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    #[should_panic(expected = "both have id")]
    fn id_collisions_name_both_components() {
        let mut registry = ComponentRegistry::new();
        let layout = Layout::new::<u32>();
        registry.register_dynamic(ComponentDesc::new("A", layout).id(ComponentId::from_raw(7)));
        registry.register_dynamic(ComponentDesc::new("B", layout).id(ComponentId::from_raw(7)));
    }
}
