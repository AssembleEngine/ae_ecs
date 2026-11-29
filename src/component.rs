//! Component registration, archetype signatures, and bundles.

use std::alloc::Layout;
use std::any::TypeId;
use std::collections::HashMap;
use std::mem;

use crate::entity::Entity;
use crate::storage::{Archetype, Storage};

/// Marker trait for values that can be stored in an archetype column.
///
/// Implement it with `#[recs::component]`.  The attribute also selects the
/// column page size for that component; `0` means a contiguous vector.
pub trait Component: Send + Sync + 'static {
    /// Elements per component column page. `0` means contiguous vector storage.
    const PAGE_SIZE: usize = 0;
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

    pub(crate) fn register(&self, registry: &mut ComponentRegistry) -> ComponentId {
        self.0.register(registry)
    }

    pub(crate) fn write(self, archetype: &mut Archetype, row: usize) {
        self.0.write(archetype, row);
    }

    pub(crate) fn insert(
        self,
        storage: &mut Storage,
        registry: &mut ComponentRegistry,
        entity: Entity,
    ) {
        self.0.insert(storage, registry, entity);
    }

    pub(crate) fn assert_type(&self, id: ComponentId, type_id: TypeId) {
        assert_eq!(
            self.type_id(),
            type_id,
            "component value type does not match {id:?}"
        );
    }
}

trait ErasedComponent: Send + Sync {
    fn component_type(&self) -> TypeId;
    fn register(&self, registry: &mut ComponentRegistry) -> ComponentId;
    fn write(self: Box<Self>, archetype: &mut Archetype, row: usize);
    fn insert(
        self: Box<Self>,
        storage: &mut Storage,
        registry: &mut ComponentRegistry,
        entity: Entity,
    );
}

impl<T: Component> ErasedComponent for T {
    fn component_type(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn register(&self, registry: &mut ComponentRegistry) -> ComponentId {
        registry.register::<T>()
    }

    fn write(self: Box<Self>, archetype: &mut Archetype, row: usize) {
        archetype.write_component(row, *self);
    }

    fn insert(
        self: Box<Self>,
        storage: &mut Storage,
        registry: &mut ComponentRegistry,
        entity: Entity,
    ) {
        storage.insert_component(registry, entity, *self);
    }
}

/// Marker trait for a world's entity-column storage configuration.
///
/// Implement it with `#[recs::entity_storage]`.  The attribute selects the
/// page size for the entity column; `0` means a contiguous vector.
pub trait EntityStorage {
    /// Entities per page. `0` means contiguous vector storage.
    const PAGE_SIZE: usize = 0;
}

/// A component's ID within the world or registry that registered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentId(pub(crate) u32);

#[derive(Clone, Debug)]
pub struct ComponentInfo {
    pub id: ComponentId,
    pub type_id: TypeId,
    pub name: &'static str,
    pub layout: Layout,
    pub page_size: usize,
    pub(crate) drop_fn: Option<unsafe fn(*mut u8)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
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

    pub(crate) fn from_ids(mut ids: Vec<ComponentId>) -> Self {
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

#[derive(Default)]
pub struct ComponentRegistry {
    by_type: HashMap<TypeId, ComponentId>,
    infos: Vec<ComponentInfo>,
}

impl ComponentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T: Component>(&mut self) -> ComponentId {
        if let Some(id) = self.by_type.get(&TypeId::of::<T>()) {
            return *id;
        }

        unsafe fn drop_ptr<T>(ptr: *mut u8) {
            std::ptr::drop_in_place(ptr as *mut T);
        }

        let id = ComponentId(self.infos.len() as u32);
        let info = ComponentInfo {
            id,
            type_id: TypeId::of::<T>(),
            name: std::any::type_name::<T>(),
            layout: Layout::new::<T>(),
            page_size: T::PAGE_SIZE,
            drop_fn: if mem::needs_drop::<T>() {
                Some(drop_ptr::<T> as unsafe fn(*mut u8))
            } else {
                None
            },
        };
        self.infos.push(info);
        self.by_type.insert(TypeId::of::<T>(), id);
        id
    }

    pub fn id_of<T: Component>(&self) -> Option<ComponentId> {
        self.by_type.get(&TypeId::of::<T>()).copied()
    }

    pub fn id_for_type(&self, type_id: TypeId) -> Option<ComponentId> {
        self.by_type.get(&type_id).copied()
    }

    pub fn info(&self, id: ComponentId) -> &ComponentInfo {
        &self.infos[id.0 as usize]
    }

    pub fn type_id(&self, id: ComponentId) -> TypeId {
        self.infos[id.0 as usize].type_id
    }

    pub fn len(&self) -> usize {
        self.infos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }
}

/// A set of component values that can initialize a row.
///
/// Tuples up to eight components are supported.  A single component is written
/// as `(T,)`; `()` creates an empty entity.
///
/// # Safety
///
/// Registration may only add entries to the registry. The registered and
/// collected types must describe the components written.
/// A successful write must initialize every declared component exactly once at
/// the supplied row. On unwind, the storage may discard partial values without
/// dropping them. Implementations must leave every other row unchanged.
pub unsafe trait Bundle: Send + 'static {
    fn register(registry: &mut ComponentRegistry);
    fn collect_types(out: &mut Vec<TypeId>);
    /// # Safety
    ///
    /// The archetype must match this bundle's signature and the row must be
    /// reserved for initialization.
    unsafe fn write(self, archetype: &mut Archetype, row: usize);
}

// SAFETY: The empty bundle declares and writes no components.
unsafe impl Bundle for () {
    fn register(_registry: &mut ComponentRegistry) {}

    fn collect_types(_out: &mut Vec<TypeId>) {}

    unsafe fn write(self, _archetype: &mut Archetype, _row: usize) {}
}

macro_rules! impl_bundle_tuple {
    ($($name:ident),+) => {
        // SAFETY: Each declared component is written once. Storage rejects
        // duplicate types before reserving a row.
        unsafe impl<$($name: Component),+> Bundle for ($($name,)+) {
            fn register(registry: &mut ComponentRegistry) {
                $(registry.register::<$name>();)+
            }

            fn collect_types(out: &mut Vec<TypeId>) {
                $(out.push(TypeId::of::<$name>());)+
            }

            #[allow(non_snake_case)]
            unsafe fn write(self, archetype: &mut Archetype, row: usize) {
                let ($($name,)+) = self;
                $(archetype.write_component::<$name>(row, $name);)+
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
