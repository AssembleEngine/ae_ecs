//! Attribute macros for `ae_ecs`.
//!
//! `#[component]` implements the component trait: name, stable id, views
//! mask and how a tag is stored. Rows per page are a property of the world, not of a component.

use proc_macro::TokenStream;
use quote::quote;
use syn::{
    Expr, Ident, Item, Result, Token,
    parse::{Parse, ParseStream},
    parse_macro_input,
};

fn item_ident(item: &Item) -> Option<(&Ident, &syn::Generics)> {
    match item {
        Item::Struct(item) => Some((&item.ident, &item.generics)),
        Item::Enum(item) => Some((&item.ident, &item.generics)),
        Item::Union(item) => Some((&item.ident, &item.generics)),
        _ => None,
    }
}

struct ComponentArgs {
    name: Option<syn::LitStr>,
    id: Option<Expr>,
    views: Option<Expr>,
    fragmenting: Option<Expr>,
}

impl Parse for ComponentArgs {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut args = Self {
            name: None,
            id: None,
            views: None,
            fragmenting: None,
        };
        if input.is_empty() {
            return Ok(args);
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
                "fragmenting" => {
                    duplicate(args.fragmenting.is_some())?;
                    args.fragmenting = Some(input.parse()?);
                }
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        "expected `name`, `id`, `views` or `fragmenting`",
                    ));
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
/// #[ae_ecs::component(views = RENDER | NET)]
/// struct Velocity { x: f32, y: f32 }
///
/// #[ae_ecs::component(name = "Hp", id = 0x1234)]
/// struct Health(u32);
///
/// #[ae_ecs::component(fragmenting = true)]
/// struct Dead;
/// ```
///
/// * `name` defaults to the bare type name (`Position`).
/// * `id` defaults to the FNV-1a 64 hash of the name, so the same component
///   has the same id in every world. Give one explicitly to fix a collision.
/// * `views` is an opaque `u32` bitmask; ae_ecs gives the bits no meaning.
/// * `fragmenting` (a `bool`, `false` by default) puts a tag, that is a
///   zero-sized component, in the archetype signature instead of a bit per
///   row. Registering a component with bytes that sets it panics.
#[proc_macro_attribute]
pub fn component(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = if attr.is_empty() {
        ComponentArgs {
            name: None,
            id: None,
            views: None,
            fragmenting: None,
        }
    } else {
        match syn::parse::<ComponentArgs>(attr) {
            Ok(args) => args,
            Err(error) => return error.to_compile_error().into(),
        }
    };
    let item = parse_macro_input!(item as Item);
    let Some((ident, generics)) = item_ident(&item) else {
        return syn::Error::new_spanned(&item, "#[component] can only be applied to a struct, enum, or union")
            .to_compile_error()
            .into();
    };
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let name = args
        .name
        .unwrap_or_else(|| syn::LitStr::new(&ident.to_string(), ident.span()));
    let id = args.id.map(|id| {
        quote! { const ID: ::ae_ecs::ComponentId = ::ae_ecs::ComponentId::from_raw(#id); }
    });
    let views = args.views.map(|views| quote! { const VIEWS: u32 = #views; });
    let fragmenting = args
        .fragmenting
        .map(|fragmenting| quote! { const FRAGMENTING: bool = #fragmenting; });

    quote! {
        #item

        impl #impl_generics ::ae_ecs::Component for #ident #ty_generics #where_clause {
            const NAME: &'static str = #name;
            #id
            #views
            #fragmenting
        }
    }
    .into()
}
