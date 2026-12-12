//! Schema memory-layout constants and the constraint-info accumulator.
//!
//! Ports `original/Physics/Source/Physics/Physics/Dynamics/Constraint/Data/hknpConstraintInfo.h`,
//! which defines both the `hknpJacobianSchemaInfo` namespace (per-schema
//! `Temps`/`Results`/`Sizeof` constants) and `hknpConstraintInfo` (the
//! accumulator each constraint atom uses to report how much schema-stream,
//! solver-result and solver-temp memory its Jacobians need).
//!
//! This crate is a float32 build (`HK_REAL_IS_DOUBLE` == 0, so `DoubleSize = 1`)
//! for 64-bit pointers (`HK_POINTER_SIZE == 8`) with `sizeof(hkVector4) == 16`,
//! so every `Sizeof` below is the literal x86_64 value from the C++ header.

/// Per-schema memory totals: the number of solver temp elements, the number of
/// solver-result slots, and the schema-stream byte size.
///
/// The atoms pass the matching [`schema`] unit struct to
/// [`ConstraintInfo::add`] / [`ConstraintInfo::add_multiple`], mirroring the
/// C++ `infoOut.add<hknpJacobianSchemaInfo::X>()` / `addMultiple<...>(n)`.
pub trait SchemaTotals {
    const TEMPS: i32;
    const RESULTS: i32;
    const SIZEOF: i32;
}

/// Unit structs carrying each constraint schema's layout constants.
///
/// Only the schemas referenced by the 27 constraint atoms are declared here.
/// The 6 compatible/placeholder schemas (contact friction 2D/3D, `SetMass`,
/// `SetCenterOfMass`, timer begin/end) plus `End`/`Goto`/`ShiftSolverResults`
/// are added in P1 together with the schema stubs (see the module docs).
pub mod schema {
    use super::SchemaTotals;

    macro_rules! schema {
        ($name:ident, $temps:expr, $results:expr, $sizeof:expr) => {
            #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
            pub struct $name;
            impl SchemaTotals for $name {
                const TEMPS: i32 = $temps;
                const RESULTS: i32 = $results;
                const SIZEOF: i32 = $sizeof;
            }
        };
    }

    schema!(Bilateral1D, 1, 1, 48);
    schema!(BilateralUserTau1D, 1, 1, 64);
    schema!(LinearLimits1D, 1, 1, 64);
    schema!(Friction1D, 2, 2, 64);
    schema!(LinearMotor1D, 2, 2, 80);
    schema!(StableBallSocket, 3, 3, 128);
    schema!(EllipticalLimit, 2, 2, 112);
    schema!(StableAngular3D, 3, 3, 96);
    schema!(Pulley1D, 1, 1, 64);
    schema!(Angular1D, 1, 1, 32);
    schema!(AngularUserTau1D, 1, 1, 48);
    schema!(AngularLimits1D, 1, 1, 48);
    schema!(AngularFriction1D, 2, 2, 48);
    schema!(AngularMotor1D, 2, 2, 64);
    schema!(AngularMotor3D, 6, 6, 128);
    schema!(WheelFriction, 2, 0, 112);
    schema!(StableStiffSpring, 1, 1, 128);
    schema!(StablePulley, 1, 1, 128);
    schema!(DeformableLinear3D, 3, 3, 176);
    schema!(DeformableAngular3D, 3, 3, 192);
    schema!(ConeLimit, 1, 1, 80);
}

/// Byte size of the schema-stream header (`hknpJacobianSchemaInfo::Header::Sizeof`),
/// 32 bytes on x86_64.
pub const HEADER_SIZE: i32 = 32;

/// Accumulator of the schema/result/temp memory a constraint requires
/// (`hknpConstraintInfo`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstraintInfo {
    /// Largest single schema size; has special meaning only inside an island.
    pub max_size_of_schema: i32,
    /// Total schema-stream bytes.
    pub size_of_schemas: i32,
    /// Total solver-result slots.
    pub num_solver_results: i32,
    /// Total solver temp elements.
    pub num_solver_elem_temps: i32,
}

impl ConstraintInfo {
    /// Resets every field to zero (`hknpConstraintInfo::clear`).
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Adds the schema-stream header (`hknpConstraintInfo::addHeader`).
    pub fn add_header(&mut self) {
        self.size_of_schemas += HEADER_SIZE;
    }

    /// Adds one schema's totals by value (`hknpConstraintInfo::add`).
    pub fn add(&mut self, schema_size: i32, num_solver_results: i32, num_solver_temp_elems: i32) {
        self.size_of_schemas += schema_size;
        self.num_solver_results += num_solver_results;
        self.num_solver_elem_temps += num_solver_temp_elems;
    }

    /// Adds one schema's totals from its [`SchemaTotals`]
    /// (`hknpConstraintInfo::add<T>()`).
    pub fn add_one<T: SchemaTotals>(&mut self) {
        self.add(T::SIZEOF, T::RESULTS, T::TEMPS);
    }

    /// Adds `n` copies of one schema's totals
    /// (`hknpConstraintInfo::addMultiple<T>(n)`).
    pub fn add_multiple<T: SchemaTotals>(&mut self, n: i32) {
        self.add(n * T::SIZEOF, n * T::RESULTS, n * T::TEMPS);
    }

    /// Accumulates another info (`hknpConstraintInfo::add(const&)`): the max
    /// tracks the larger single-schema size, the rest sums.
    pub fn add_info(&mut self, delta: &ConstraintInfo) {
        self.max_size_of_schema = self.max_size_of_schema.max(delta.max_size_of_schema);
        self.max_size_of_schema = self.max_size_of_schema.max(delta.size_of_schemas);
        self.size_of_schemas += delta.size_of_schemas;
        self.num_solver_results += delta.num_solver_results;
        self.num_solver_elem_temps += delta.num_solver_elem_temps;
    }

    /// Subtracts another info (`hknpConstraintInfo::sub(const&)`).
    pub fn sub_info(&mut self, delta: &ConstraintInfo) {
        self.size_of_schemas -= delta.size_of_schemas;
        self.num_solver_results -= delta.num_solver_results;
        self.num_solver_elem_temps -= delta.num_solver_elem_temps;
    }

    /// Island merge that only tracks the max schema size, not the sum
    /// (`hknpConstraintInfo::merge(const&)`).
    pub fn merge(&mut self, delta: &ConstraintInfo) {
        self.max_size_of_schema = self.max_size_of_schema.max(delta.max_size_of_schema);
        self.size_of_schemas += delta.size_of_schemas;
        self.num_solver_results += delta.num_solver_results;
        self.num_solver_elem_temps += delta.num_solver_elem_temps;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_constants_match_sdk() {
        use schema::*;

        assert_eq!(<Bilateral1D as SchemaTotals>::SIZEOF, 48);
        assert_eq!(<BilateralUserTau1D as SchemaTotals>::SIZEOF, 64);
        assert_eq!(<StableBallSocket as SchemaTotals>::SIZEOF, 128);
        assert_eq!(<StableStiffSpring as SchemaTotals>::SIZEOF, 128);
        assert_eq!(<StablePulley as SchemaTotals>::SIZEOF, 128);
        assert_eq!(<DeformableLinear3D as SchemaTotals>::SIZEOF, 176);
        assert_eq!(<DeformableAngular3D as SchemaTotals>::SIZEOF, 192);
        assert_eq!(<WheelFriction as SchemaTotals>::RESULTS, 0);
        assert_eq!(HEADER_SIZE, 32);
    }

    #[test]
    fn constraint_info_accumulates() {
        let mut info = ConstraintInfo::default();
        info.add_header();
        info.add_one::<schema::Bilateral1D>();
        info.add_multiple::<schema::Friction1D>(2);

        assert_eq!(info.size_of_schemas, 32 + 48 + 2 * 64);
        assert_eq!(info.num_solver_results, 1 + 2 * 2);
        assert_eq!(info.num_solver_elem_temps, 1 + 2 * 2);

        let mut merged = ConstraintInfo::default();
        merged.add_info(&info);
        assert_eq!(merged.size_of_schemas, info.size_of_schemas);
        // `add(const&)` tracks the larger of delta.max and delta.size_of_schemas.
        assert_eq!(merged.max_size_of_schema, info.size_of_schemas);
    }
}
