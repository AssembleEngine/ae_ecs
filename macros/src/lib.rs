//! Attribute macros for `recs`.
//!
//! `#[component]` implements the component trait with a per-type page size.
//! `#[entity_storage]` marks a type that configures the entity column page size
//! for a world.

use proc_macro::TokenStream;
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    parse_macro_input, Expr, Ident, Item, Result, Token,
};

struct PageSizeArgs {
    page_size: Expr,
}

impl Default for PageSizeArgs {
    fn default() -> Self {
        Self {
            page_size: syn::parse_quote!(0usize),
        }
    }
}

impl Parse for PageSizeArgs {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        if input.is_empty() {
            return Ok(Self::default());
        }

        // Accept both `#[component]` (zero) and `#[component(256)]`.
        if input.peek(syn::LitInt) {
            let page_size = input.parse()?;
            if !input.is_empty() {
                return Err(input.error("unexpected tokens after page size"));
            }
            return Ok(Self { page_size });
        }

        let key: Ident = input.parse()?;
        if key != "page_size" {
            return Err(syn::Error::new(
                key.span(),
                "expected `page_size = <usize>`",
            ));
        }
        input.parse::<Token![=]>()?;
        let page_size = input.parse()?;
        if !input.is_empty() {
            return Err(input.error("unexpected tokens after page size"));
        }
        Ok(Self { page_size })
    }
}

fn parse_page_size(attr: TokenStream) -> std::result::Result<PageSizeArgs, TokenStream> {
    if attr.is_empty() {
        Ok(PageSizeArgs::default())
    } else {
        syn::parse::<PageSizeArgs>(attr).map_err(|error| error.to_compile_error().into())
    }
}

fn item_ident(item: &Item) -> Option<(&Ident, &syn::Generics)> {
    match item {
        Item::Struct(item) => Some((&item.ident, &item.generics)),
        Item::Enum(item) => Some((&item.ident, &item.generics)),
        Item::Union(item) => Some((&item.ident, &item.generics)),
        _ => None,
    }
}

/// Implements [`recs::Component`] for a struct, enum, or union.
///
/// The optional page size controls that component's column layout:
///
/// ```ignore
/// #[recs::component]
/// struct Position { x: f32, y: f32 }
///
/// #[recs::component(page_size = 1024)]
/// struct Velocity { x: f32, y: f32 }
/// ```
///
/// A page size of `0` means a contiguous vector.  Non-zero values must be a
/// power of two.
#[proc_macro_attribute]
pub fn component(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = match parse_page_size(attr) {
        Ok(args) => args,
        Err(error) => return error,
    };
    let item = parse_macro_input!(item as Item);
    let Some((ident, generics)) = item_ident(&item) else {
        return syn::Error::new_spanned(
            &item,
            "#[component] can only be applied to a struct, enum, or union",
        )
        .to_compile_error()
        .into();
    };
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let page_size = &args.page_size;

    quote! {
        #item

        impl #impl_generics ::recs::Component for #ident #ty_generics #where_clause {
            const PAGE_SIZE: usize = #page_size;
        }

        const _: () = {
            let page_size: usize = #page_size;
            assert!(
                page_size == 0 || page_size.is_power_of_two(),
                "component page size must be 0 or a power of two"
            );
        };
    }
    .into()
}

/// Marks a type as the entity-column storage configuration for a world.
///
/// ```ignore
/// use recs::EntityStorage;
///
/// #[recs::entity_storage(page_size = 512)]
/// struct Entities;
///
/// let mut world = recs::World::new_custom::<1, { Entities::PAGE_SIZE }>(None);
/// ```
///
/// A page size of `0` means a contiguous vector.  Non-zero values must be a
/// power of two.
#[proc_macro_attribute]
pub fn entity_storage(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = match parse_page_size(attr) {
        Ok(args) => args,
        Err(error) => return error,
    };
    let item = parse_macro_input!(item as Item);
    let Some((ident, generics)) = item_ident(&item) else {
        return syn::Error::new_spanned(
            &item,
            "#[entity_storage] can only be applied to a struct, enum, or union",
        )
        .to_compile_error()
        .into();
    };
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let page_size = &args.page_size;

    quote! {
        #item

        impl #impl_generics ::recs::EntityStorage for #ident #ty_generics #where_clause {
            const PAGE_SIZE: usize = #page_size;
        }

        const _: () = {
            let page_size: usize = #page_size;
            assert!(
                page_size == 0 || page_size.is_power_of_two(),
                "entity storage page size must be 0 or a power of two"
            );
        };
    }
    .into()
}
