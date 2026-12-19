//! Entity handles and the generation-safe entity index.
//!
//! The layout mirrors Flecs: the low 32 bits are the numeric index, the high 32
//! bits are a generation.  Reusing an index increments the generation, so a
//! stale handle can be detected.

use std::fmt;

/// An entity handle. It is a plain `u64` in memory, so entity columns can be
/// copied as raw bytes between worlds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct Entity(u64);

impl Entity {
    /// The null entity. Numeric index 0 is reserved and never allocated.
    pub const NULL: Entity = Entity(0);

    /// The entity whose [`id`](Self::id) is `id`.
    #[inline]
    pub const fn from_raw(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    pub const fn from_parts(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | index as u64)
    }

    #[inline]
    pub(crate) fn new(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | index as u64)
    }

    #[inline]
    pub fn index(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    pub fn id(self) -> u64 {
        self.0
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Entity({}:gen{})", self.index(), self.generation())
    }
}

impl fmt::Display for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.index(), self.generation())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct Location {
    pub archetype: crate::store::ArchetypeId,
    pub row: usize,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct EntityMeta {
    pub generation: u32,
    pub alive: bool,
    pub location: Option<Location>,
}

impl EntityMeta {
    pub fn dead(generation: u32) -> Self {
        Self {
            generation,
            alive: false,
            location: None,
        }
    }
}
