//! Attribute macros for `ae_ecs`.
//!
//! `#[component]` implements the component trait: name, stable id, views mask
//! and page size.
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

struct ComponentArgs {
    page_size: Option<Expr>,
    name: Option<syn::LitStr>,
    id: Option<Expr>,
    views: Option<Expr>,
}

impl Parse for ComponentArgs {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut args = Self {
            page_size: None,
            name: None,
            id: None,
            views: None,
        };
        if input.is_empty() {
            return Ok(args);
        }
        // `#[component(256)]` is a bare page size.
        if input.peek(syn::LitInt)
            && (input.peek2(Token![,]) || {
                let fork = input.fork();
                fork.parse::<syn::LitInt>().is_ok() && fork.is_empty()
            })
        {
            args.page_size = Some(input.parse()?);
            if input.is_empty() {
                return Ok(args);
            }
            input.parse::<Token![,]>()?;
        }
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            let duplicate = |set: bool| {
                if set {
                    Err(syn::Error::new(key.span(), format!("`{key}` given twice")))
                } else {
                    Ok(())
                }
            };
            match key.to_string().as_str() {
                "page_size" => {
                    duplicate(args.page_size.is_some())?;
                    args.page_size = Some(input.parse()?);
                }
                "name" => {
                    duplicate(args.name.is_some())?;
                    args.name = Some(input.parse()?);
                }
                "id" => {
                    duplicate(args.id.is_some())?;
                    args.id = Some(input.parse()?);
                }
                "views" => {
                    duplicate(args.views.is_some())?;
                    args.views = Some(input.parse()?);
                }
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        "expected `page_size`, `name`, `id` or `views`",
                    ))
                }
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        Ok(args)
    }
}

/// Implements [`ae_ecs::Component`] for a struct, enum, or union.
///
/// ```ignore
/// #[ae_ecs::component]
/// struct Position { x: f32, y: f32 }
///
/// #[ae_ecs::component(page_size = 1024, views = RENDER | NET)]
/// struct Velocity { x: f32, y: f32 }
///
/// #[ae_ecs::component(name = "Hp", id = 0x1234)]
/// struct Health(u32);
/// ```
///
/// * `name` defaults to the bare type name (`Position`).
/// * `id` defaults to the FNV-1a 64 hash of the name, so the same component
///   has the same id in every world. Give one explicitly to fix a collision.
/// * `views` is an opaque `u32` bitmask; ae_ecs gives the bits no meaning.
/// * `page_size` (also accepted bare, `#[component(256)]`) selects paged
///   columns; `0`, the default, means a contiguous vector. Non-zero values
///   must be powers of two.
#[proc_macro_attribute]
pub fn component(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = if attr.is_empty() {
        ComponentArgs {
            page_size: None,
            name: None,
            id: None,
            views: None,
        }
    } else {
        match syn::parse::<ComponentArgs>(attr) {
            Ok(args) => args,
            Err(error) => return error.to_compile_error().into(),
        }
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
    let page_size = args.page_size.unwrap_or_else(|| syn::parse_quote!(0usize));
    let name = args
        .name
        .unwrap_or_else(|| syn::LitStr::new(&ident.to_string(), ident.span()));
    let id = args.id.map(|id| {
        quote! { const ID: ::ae_ecs::ComponentId = ::ae_ecs::ComponentId::from_raw(#id); }
    });
    let views = args
        .views
        .map(|views| quote! { const VIEWS: u32 = #views; });

    quote! {
        #item

        impl #impl_generics ::ae_ecs::Component for #ident #ty_generics #where_clause {
            const NAME: &'static str = #name;
            #id
            #views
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
/// use ae_ecs::EntityStorage;
///
/// #[ae_ecs::entity_storage(page_size = 512)]
/// struct Entities;
///
/// let mut world = ae_ecs::World::new_custom::<1, { Entities::PAGE_SIZE }>();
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

        impl #impl_generics ::ae_ecs::EntityStorage for #ident #ty_generics #where_clause {
            const PAGE_SIZE: usize = #page_size;
        }

        const _: () = {
            let page_size: usize = #page_size;
            assert!(
                page_size == 0 || page_size.is_power_of_two(),
                "entity store page size must be 0 or a power of two"
            );
        };
    }
    .into()
}
