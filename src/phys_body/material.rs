//! `hknpMaterial` + `hknpMaterialLibrary` subset — per-body collision material
//! values and their combination rules.
//!
//! Rust port of `original/Physics/Source/Physics/Physics/Dynamics/Material/`
//! (`hknpMaterial.h/.inl`, `hknpMaterialId.h`, `hknpMaterialLibrary` storage
//! subset).
//!
//! | Rust item | Original C++ | Notes |
//! |---|---|---|
//! | [`Material`] | `hknpMaterial` | friction/restitution/welding tolerance values + combine policies |
//! | [`MaterialLibrary`] | `hknpMaterialLibrary` | id-indexed storage; the four `PRESET_*` ids are pre-populated |
//! | [`combine_values`] | `hknpMaterial_getCombinedMaterialValue` | policy priority + tie-break + arithmetic, faithfully ported |
//!
//! # Deviations from the SDK
//!
//! - Surface velocity, trigger types, mass changer and soft contacts are not
//!   ported (their modifiers/engine paths do not exist here). The four
//!   `PRESET_*` materials therefore share the default values, but all four ids
//!   remain valid so existing body cinfo ids keep resolving.
//! - Impulse clipping is available as a world-level opt-in semantic subset
//!   (`max_contact_impulse` and `fraction_of_clipped_impulse_to_apply`). It
//!   caps each solver iteration's normal impulse increment; the SDK's
//!   `ContactImpulseExceededEvents`, clip modes and byte-level Jacobian fields
//!   are not ported.
//! - [`Material::welding_tolerance`] is the SDK `m_weldingTolerance` value
//!   (default `0.05`, combined with `MAX`). It is only consumed when contact
//!   welding is explicitly enabled on the world; the opt-in neighbor-welding
//!   subset lives in `phys_collide::welding` and does not traverse composite
//!   shape leaves.
//! - The combine-policy priority table (`hknpGlobals::getMaterialCombinePolicyPriority`)
//!   ships all-zero in the SDK; priorities are kept as a constant here. With
//!   equal priorities the tie-break takes the numerically larger policy
//!   (exactly what the SDK's `(priority << 16) | policy` max produces).
//! - `m_staticFriction` combines with `COMBINE_MAX` as in the SDK. The extra
//!   over dynamic friction is added to the contact row when the previous
//!   step's friction impulse did not saturate. The optional velocity-RHS
//!   feedback (`WorldCinfo::with_velocity_friction_switch`, default off) adds
//!   the SDK's cross-step static/dynamic switch subset.

/// How two materials' friction/restitution values are combined
/// (`hknpMaterial::CombinePolicy`).
///
/// The enum discriminants match the C++ order; the priority tie-break relies
/// on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CombinePolicy {
    /// `sqrt(frictionA * frictionB)`.
    #[default]
    GeometricMean = 0,
    /// `min(frictionA, frictionB)`.
    Min = 1,
    /// `max(frictionA, frictionB)`.
    Max = 2,
    /// `(frictionA + frictionB) / 2`.
    ArithmeticMean = 3,
    /// `frictionA * frictionB`.
    Mul = 4,
}

impl CombinePolicy {
    const fn from_discriminant(value: u32) -> Self {
        match value {
            1 => CombinePolicy::Min,
            2 => CombinePolicy::Max,
            3 => CombinePolicy::ArithmeticMean,
            4 => CombinePolicy::Mul,
            _ => CombinePolicy::GeometricMean,
        }
    }

    /// `hknpGlobals::getMaterialCombinePolicyPriority` — the default table is
    /// all-zero (`hknpGlobals.h:51`), so every policy has equal priority and
    /// the tie-break falls to the policy enum value.
    const fn priority(self) -> u32 {
        let _ = self;
        0
    }
}

/// Per-body collision material values (`hknpMaterial` subset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Dynamic friction (`m_dynamicFriction`, default `0.5`).
    pub dynamic_friction: f32,
    /// Static friction (`m_staticFriction`, default `0.5`). Combines with
    /// `COMBINE_MAX` always; the extra over dynamic friction is fed through
    /// the contact cache (see module docs).
    pub static_friction: f32,
    /// Restitution (`m_restitution`, default `0.0`).
    pub restitution: f32,
    /// Dynamic friction combine policy (`m_frictionCombinePolicy`, default
    /// `COMBINE_MIN`).
    pub friction_combine_policy: CombinePolicy,
    /// Restitution combine policy (`m_restitutionCombinePolicy`, default
    /// `COMBINE_MAX`).
    pub restitution_combine_policy: CombinePolicy,
    /// Welding tolerance (`m_weldingTolerance`, default `0.05`). Combined
    /// with `MAX`; consumed only when contact welding is opted in.
    pub welding_tolerance: f32,
    /// Normal impulse increment cap (`m_maxContactImpulse`, default
    /// `f32::MAX`). Combined with `MIN`; consumed only when impulse clipping
    /// is opted in on the world.
    pub max_contact_impulse: f32,
    /// Fraction of the cap to apply once an increment is clipped
    /// (`m_fractionOfClippedImpulseToApply`, default `1.0`). Combined with
    /// `MIN` and clamped to `[0, 1]`.
    pub fraction_of_clipped_impulse_to_apply: f32,
    /// User data, not used by the engine (`m_userData`).
    pub user_data: u64,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            dynamic_friction: 0.5,
            static_friction: 0.5,
            restitution: 0.0,
            friction_combine_policy: CombinePolicy::Min,
            restitution_combine_policy: CombinePolicy::Max,
            welding_tolerance: 0.05,
            max_contact_impulse: f32::MAX,
            fraction_of_clipped_impulse_to_apply: 1.0,
            user_data: 0,
        }
    }
}

impl Material {
    /// The SDK `hknpMaterial()` default values.
    pub const DEFAULT: Self = Self {
        dynamic_friction: 0.5,
        static_friction: 0.5,
        restitution: 0.0,
        friction_combine_policy: CombinePolicy::Min,
        restitution_combine_policy: CombinePolicy::Max,
        welding_tolerance: 0.05,
        max_contact_impulse: f32::MAX,
        fraction_of_clipped_impulse_to_apply: 1.0,
        user_data: 0,
    };

    /// Set the dynamic friction coefficient.
    #[must_use]
    pub fn with_dynamic_friction(mut self, friction: f32) -> Self {
        self.dynamic_friction = friction;
        self
    }

    /// Set the static friction coefficient.
    #[must_use]
    pub fn with_static_friction(mut self, friction: f32) -> Self {
        self.static_friction = friction;
        self
    }

    /// Set the restitution coefficient.
    #[must_use]
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution;
        self
    }

    /// Set the dynamic friction combine policy.
    #[must_use]
    pub fn with_friction_combine_policy(mut self, policy: CombinePolicy) -> Self {
        self.friction_combine_policy = policy;
        self
    }

    /// Set the restitution combine policy.
    #[must_use]
    pub fn with_restitution_combine_policy(mut self, policy: CombinePolicy) -> Self {
        self.restitution_combine_policy = policy;
        self
    }

    /// Set the welding tolerance (`hknpMaterial::m_weldingTolerance`).
    #[must_use]
    pub fn with_welding_tolerance(mut self, tolerance: f32) -> Self {
        self.welding_tolerance = tolerance;
        self
    }

    /// Set the normal impulse increment cap (`m_maxContactImpulse`).
    #[must_use]
    pub fn with_max_contact_impulse(mut self, max_impulse: f32) -> Self {
        self.max_contact_impulse = max_impulse;
        self
    }

    /// Set the applied fraction once an increment is clipped
    /// (`m_fractionOfClippedImpulseToApply`). Non-finite values become `0.0`.
    #[must_use]
    pub fn with_fraction_of_clipped_impulse_to_apply(mut self, fraction: f32) -> Self {
        self.fraction_of_clipped_impulse_to_apply = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }
}

/// Combine two values with the policies of their owning materials
/// (`hknpMaterial_getCombinedMaterialValue`).
///
/// The two policies are packed as `(priority << 16) | policy` and the maximum
/// wins; with the all-zero default priority table this reduces to "higher
/// policy enum wins on ties". The winning policy then selects the arithmetic.
pub fn combine_values(
    value_a: f32,
    policy_a: CombinePolicy,
    value_b: f32,
    policy_b: CombinePolicy,
) -> f32 {
    let priority_plus_policy_a = policy_a.priority() << 16 | policy_a as u32;
    let priority_plus_policy_b = policy_b.priority() << 16 | policy_b as u32;
    let policy =
        CombinePolicy::from_discriminant(priority_plus_policy_a.max(priority_plus_policy_b) & 0xFF);
    match policy {
        CombinePolicy::GeometricMean => (value_a * value_b).sqrt(),
        CombinePolicy::Min => value_a.min(value_b),
        CombinePolicy::Max => value_a.max(value_b),
        CombinePolicy::ArithmeticMean => (value_a + value_b) * 0.5,
        CombinePolicy::Mul => value_a * value_b,
    }
}

/// Combined dynamic friction of two materials
/// (`hknpMaterial::getCombinedDynamicFriction`).
pub fn combined_dynamic_friction(material_a: &Material, material_b: &Material) -> f32 {
    combine_values(
        material_a.dynamic_friction,
        material_a.friction_combine_policy,
        material_b.dynamic_friction,
        material_b.friction_combine_policy,
    )
}

/// Combined static friction of two materials
/// (`hknpMaterial::getCombinedStaticFriction`): the combine policy is always
/// `COMBINE_MAX` regardless of the materials' policies.
pub fn combined_static_friction(material_a: &Material, material_b: &Material) -> f32 {
    material_a.static_friction.max(material_b.static_friction)
}

/// Extra friction stored in the manifold collision cache
/// (`hknpManifoldCollisionCache::initMaterialAndShapeSettings`).
///
/// The SDK stores `max(static - dynamic, 0)` and multiplies it by the
/// previous step's friction-RHS multiplier when building the Jacobian.
pub fn static_friction_extra(material_a: &Material, material_b: &Material) -> f32 {
    (combined_static_friction(material_a, material_b)
        - combined_dynamic_friction(material_a, material_b))
    .max(0.0)
}

/// Combined restitution of two materials
/// (`hknpMaterial::getCombinedRestitution`).
pub fn combined_restitution(material_a: &Material, material_b: &Material) -> f32 {
    combine_values(
        material_a.restitution,
        material_a.restitution_combine_policy,
        material_b.restitution,
        material_b.restitution_combine_policy,
    )
}

/// Combined welding tolerance of two materials
/// (`hknpMaterial::getCombinedWeldingTolerance`): the maximum of both values,
/// independent of the friction/restitution combine policies.
pub fn combined_welding_tolerance(material_a: &Material, material_b: &Material) -> f32 {
    material_a
        .welding_tolerance
        .max(material_b.welding_tolerance)
}

/// Combined impulse clipping cap (`hknpMaterial` cacheless path): the smaller
/// of the two materials' caps wins.
pub fn combined_max_contact_impulse(material_a: &Material, material_b: &Material) -> f32 {
    material_a
        .max_contact_impulse
        .min(material_b.max_contact_impulse)
}

/// Combined fraction of a clipped increment to apply: the smaller of the two
/// materials' fractions wins, then clamps to `[0, 1]` (non-finite -> `0`).
pub fn combined_clipped_impulse_fraction(material_a: &Material, material_b: &Material) -> f32 {
    let fraction = material_a
        .fraction_of_clipped_impulse_to_apply
        .min(material_b.fraction_of_clipped_impulse_to_apply);
    if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Id-indexed material storage (`hknpMaterialLibrary` subset).
///
/// The four `PRESET_*` ids are pre-populated with [`Material::DEFAULT`] values
/// (their SDK trigger-type differences are not ported). Lookups of invalid or
/// out-of-range ids fall back to the default preset, matching the SDK's
/// behaviour of bodies always carrying a resolvable material.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialLibrary {
    materials: Vec<Material>,
}

impl Default for MaterialLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialLibrary {
    /// The default library: the four SDK preset ids, all [`Material::DEFAULT`].
    pub fn new() -> Self {
        Self {
            materials: vec![Material::DEFAULT; 4],
        }
    }

    /// Build a library from explicit materials; index 0 is the fallback
    /// material for invalid ids.
    pub fn from_materials(materials: Vec<Material>) -> Self {
        Self { materials }
    }

    /// Resolve `id` (`hknpMaterialLibrary::getMaterial` subset).
    ///
    /// Invalid or out-of-range ids resolve to the material at index 0 (the
    /// `PRESET_DEFAULT` slot); an empty library yields [`Material::DEFAULT`].
    pub fn get(&self, id: crate::phys_types::MaterialId) -> Material {
        if id.is_valid() {
            if let Some(material) = self.materials.get(id.raw() as usize) {
                return *material;
            }
        }
        self.materials.first().copied().unwrap_or(Material::DEFAULT)
    }

    /// Replace the material at `id`; out-of-range ids grow the storage.
    pub fn set(&mut self, id: crate::phys_types::MaterialId, material: Material) {
        let index = id.raw() as usize;
        if index >= self.materials.len() {
            self.materials.resize(index + 1, Material::DEFAULT);
        }
        self.materials[index] = material;
    }

    /// Number of stored materials.
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Whether the library stores no materials at all.
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_types::MaterialId;

    #[test]
    fn default_material_matches_sdk_constructor() {
        let material = Material::DEFAULT;
        assert_eq!(material.dynamic_friction, 0.5);
        assert_eq!(material.static_friction, 0.5);
        assert_eq!(material.restitution, 0.0);
        assert_eq!(material.friction_combine_policy, CombinePolicy::Min);
        assert_eq!(material.restitution_combine_policy, CombinePolicy::Max);
    }

    #[test]
    fn default_library_resolves_all_presets() {
        let library = MaterialLibrary::new();
        for id in [
            MaterialId::PRESET_DEFAULT,
            MaterialId::PRESET_BROAD_PHASE_TRIGGER,
            MaterialId::PRESET_NARROW_PHASE_TRIGGER,
            MaterialId::PRESET_CONTACT_SOLVER_TRIGGER,
        ] {
            assert_eq!(library.get(id), Material::DEFAULT);
        }
        assert_eq!(library.len(), 4);
    }

    #[test]
    fn invalid_and_out_of_range_ids_fall_back_to_default_preset() {
        let mut library = MaterialLibrary::new();
        library.set(
            MaterialId::new(7),
            Material::DEFAULT.with_dynamic_friction(0.9),
        );
        assert_eq!(library.get(MaterialId::new(7)).dynamic_friction, 0.9);
        assert_eq!(library.get(MaterialId::INVALID), Material::DEFAULT);
        assert_eq!(library.get(MaterialId::new(100)), Material::DEFAULT);
    }

    #[test]
    fn combine_values_selects_arithmetic_by_policy_priority_tiebreak() {
        // Equal priorities: the numerically larger policy wins.
        // Min(1) vs Max(2) -> Max.
        assert_eq!(
            combine_values(0.3, CombinePolicy::Min, 0.7, CombinePolicy::Max),
            0.7
        );
        assert_eq!(
            combine_values(0.7, CombinePolicy::Max, 0.3, CombinePolicy::Min),
            0.7
        );
        // Mul(4) beats everything except nothing in the default table.
        assert_eq!(
            combine_values(0.5, CombinePolicy::Mul, 0.4, CombinePolicy::GeometricMean),
            0.5 * 0.4
        );
        // Equal policies use that policy's arithmetic.
        assert_eq!(
            combine_values(0.3, CombinePolicy::Min, 0.7, CombinePolicy::Min),
            0.3
        );
        assert_eq!(
            combine_values(
                0.3,
                CombinePolicy::ArithmeticMean,
                0.7,
                CombinePolicy::ArithmeticMean
            ),
            0.5
        );
        assert_eq!(
            combine_values(
                0.4,
                CombinePolicy::GeometricMean,
                0.9,
                CombinePolicy::GeometricMean
            ),
            (0.4f32 * 0.9).sqrt()
        );
    }

    #[test]
    fn combined_friction_and_restitution_follow_material_policies() {
        let a = Material::DEFAULT
            .with_dynamic_friction(0.2)
            .with_restitution(0.3);
        let b = Material::DEFAULT
            .with_dynamic_friction(0.8)
            .with_restitution(0.6)
            .with_friction_combine_policy(CombinePolicy::Max)
            .with_restitution_combine_policy(CombinePolicy::Mul);
        // Friction: Max(2) beats Min(1) -> 0.8.
        assert_eq!(combined_dynamic_friction(&a, &b), 0.8);
        // Restitution: Mul(4) beats Max(2) -> 0.3 * 0.6.
        assert_eq!(combined_restitution(&a, &b), 0.3 * 0.6);
        // Static friction is always MAX.
        let c = Material::DEFAULT.with_static_friction(0.9);
        assert_eq!(combined_static_friction(&a, &c), 0.9);
        assert_eq!(combined_static_friction(&c, &a), 0.9);
    }

    #[test]
    fn identical_default_materials_combine_to_default_values() {
        let material = Material::DEFAULT;
        // Min policy on friction: min(0.5, 0.5) == 0.5 keeps legacy behaviour.
        assert_eq!(combined_dynamic_friction(&material, &material), 0.5);
        assert_eq!(combined_restitution(&material, &material), 0.0);
    }

    #[test]
    fn welding_tolerance_defaults_and_combines_with_max() {
        let default = Material::DEFAULT;
        assert_eq!(default.welding_tolerance, 0.05);
        assert_eq!(Material::default().welding_tolerance, 0.05);
        assert_eq!(combined_welding_tolerance(&default, &default), 0.05);

        let small = default.with_welding_tolerance(0.01);
        let large = default.with_welding_tolerance(0.2);
        assert_eq!(small.welding_tolerance, 0.01);
        assert_eq!(combined_welding_tolerance(&small, &large), 0.2);
        assert_eq!(combined_welding_tolerance(&large, &small), 0.2);

        // The new field is additive: friction/restitution combinations stay put.
        assert_eq!(combined_dynamic_friction(&large, &default), 0.5);
        assert_eq!(combined_static_friction(&large, &default), 0.5);
        assert_eq!(combined_restitution(&large, &default), 0.0);
    }

    #[test]
    fn static_friction_extra_is_positive_part_of_static_minus_dynamic() {
        let default = Material::DEFAULT;
        assert_eq!(static_friction_extra(&default, &default), 0.0);

        let slippery = Material::DEFAULT
            .with_dynamic_friction(0.05)
            .with_static_friction(0.9)
            .with_friction_combine_policy(CombinePolicy::Min);
        // Combined dynamic uses MIN (0.05 vs 0.5), static uses MAX (0.9 vs 0.5).
        assert!((static_friction_extra(&slippery, &default) - 0.85).abs() < 1e-6);

        let mostly_dynamic = Material::DEFAULT
            .with_dynamic_friction(0.8)
            .with_static_friction(0.2)
            .with_friction_combine_policy(CombinePolicy::Max);
        assert_eq!(static_friction_extra(&mostly_dynamic, &default), 0.0);
    }

    #[test]
    fn impulse_clipping_defaults_and_combines_with_min() {
        let default = Material::DEFAULT;
        assert_eq!(default.max_contact_impulse, f32::MAX);
        assert_eq!(default.fraction_of_clipped_impulse_to_apply, 1.0);
        assert_eq!(Material::default(), default);
        assert_eq!(combined_max_contact_impulse(&default, &default), f32::MAX);
        assert_eq!(combined_clipped_impulse_fraction(&default, &default), 1.0);

        let low = default
            .with_max_contact_impulse(2.0)
            .with_fraction_of_clipped_impulse_to_apply(0.25);
        let high = default
            .with_max_contact_impulse(8.0)
            .with_fraction_of_clipped_impulse_to_apply(0.75);
        assert_eq!(combined_max_contact_impulse(&low, &high), 2.0);
        assert_eq!(combined_max_contact_impulse(&high, &low), 2.0);
        assert_eq!(combined_clipped_impulse_fraction(&low, &high), 0.25);
        assert_eq!(combined_clipped_impulse_fraction(&high, &low), 0.25);

        let invalid = default
            .with_max_contact_impulse(-1.0)
            .with_fraction_of_clipped_impulse_to_apply(f32::NAN);
        assert_eq!(invalid.max_contact_impulse, -1.0);
        assert_eq!(invalid.fraction_of_clipped_impulse_to_apply, 0.0);
        assert_eq!(combined_clipped_impulse_fraction(&invalid, &default), 0.0);
    }
}
