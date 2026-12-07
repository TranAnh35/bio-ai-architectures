/-
MGDAN.Basic: Axiom-free algebraic foundation for Full-Lifecycle Tripartite-MGDAN Formalization.

Every algebraic property is packaged in the `OrderedScalar` typeclass (0 global `axiom`,
0 `sorry`), holding identically over ℝ, ℚ, or any ordered commutative ring.
-/

namespace MGDAN

/-- Standard ordered commutative ring interface (typeclass, zero global axioms). -/
class OrderedScalar (R : Type) where
  zero : R
  one : R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  le : R → R → Prop
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_zero : ∀ a, add a zero = a
  sub_zero : ∀ a, sub a zero = a
  sub_self : ∀ a, sub a a = zero
  sub_add_cancel : ∀ a b, add (sub a b) b = a
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  zero_mul : ∀ a, mul zero a = zero
  mul_zero : ∀ a, mul a zero = zero
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  add_le_add : ∀ {a b c d}, le a b → le c d → le (add a c) (add b d)
  sub_le_sub_right : ∀ {a b c}, le a b → le (sub a c) (sub b c)
  sub_le_sub_left : ∀ {a b c}, le a b → le (sub c b) (sub c a)
  mul_le_mul_of_nonneg_left : ∀ {a b c}, le a b → le zero c → le (mul c a) (mul c b)
  mul_le_mul_of_nonneg_right : ∀ {a b c}, le a b → le zero c → le (mul a c) (mul b c)
  sub_nonneg_of_le : ∀ {a b}, le a b → le zero (sub b a)
  zero_le_one : le zero one
  min : R → R → R
  max : R → R → R
  min_le_left : ∀ a b, le (min a b) a
  min_le_right : ∀ a b, le (min a b) b
  le_min : ∀ {a b c}, le a b → le a c → le a (min b c)
  le_max_left : ∀ a b, le a (max a b)
  le_max_right : ∀ a b, le b (max a b)
  max_le : ∀ {a b c}, le a c → le b c → le (max a b) c

section Lemmas

variable {R : Type} [S : OrderedScalar R]

local notation "𝟘" => S.zero
local notation "𝟙" => S.one
local infixl:65 " ⊞ " => S.add
local infixl:65 " ⊟ " => S.sub
local infixl:70 " ⊠ " => S.mul
local infix:50 " ≼ " => S.le

theorem mul_nonneg {a b : R} (ha : 𝟘 ≼ a) (hb : 𝟘 ≼ b) : 𝟘 ≼ a ⊠ b := by
  have h := S.mul_le_mul_of_nonneg_right ha hb
  rw [S.zero_mul] at h
  exact h

theorem add_nonneg {a b : R} (ha : 𝟘 ≼ a) (hb : 𝟘 ≼ b) : 𝟘 ≼ a ⊞ b := by
  have h := S.add_le_add ha hb
  rw [S.zero_add] at h
  exact h

theorem le_add_of_nonneg_right {a b : R} (hb : 𝟘 ≼ b) : a ≼ a ⊞ b := by
  have h := S.add_le_add (S.le_refl a) hb
  rw [S.add_zero] at h
  exact h

theorem le_add_of_nonneg_left {a b : R} (ha : 𝟘 ≼ a) : b ≼ a ⊞ b := by
  have h := S.add_le_add ha (S.le_refl b)
  rw [S.zero_add] at h
  exact h

theorem sub_le_zero_of_le {a b : R} (h : a ≼ b) : a ⊟ b ≼ 𝟘 := by
  have h1 := S.sub_le_sub_right (c := b) h
  rw [S.sub_self] at h1
  exact h1

theorem max_eq_left {a b : R} (h : b ≼ a) : S.max a b = a :=
  S.le_antisymm (S.max_le (S.le_refl a) h) (S.le_max_left a b)

theorem max_eq_right {a b : R} (h : a ≼ b) : S.max a b = b :=
  S.le_antisymm (S.max_le h (S.le_refl b)) (S.le_max_right a b)

theorem min_eq_left {a b : R} (h : a ≼ b) : S.min a b = a :=
  S.le_antisymm (S.min_le_left a b) (S.le_min (S.le_refl a) h)

theorem min_eq_right {a b : R} (h : b ≼ a) : S.min a b = b :=
  S.le_antisymm (S.min_le_right a b) (S.le_min h (S.le_refl b))

/-- Rectified linear unit `max(0, x)`. -/
def relu (x : R) : R :=
  S.max 𝟘 x

theorem relu_nonneg (x : R) : 𝟘 ≼ relu x :=
  S.le_max_left 𝟘 x

theorem relu_eq_zero_of_le_zero {x : R} (hx : x ≼ 𝟘) : relu x = 𝟘 :=
  max_eq_left hx

theorem relu_zero : relu (R := R) 𝟘 = 𝟘 :=
  relu_eq_zero_of_le_zero (S.le_refl 𝟘)

/-- Clip any scalar into `[0, 1]`: `min(1, max(0, x))`. -/
def clipUnit (x : R) : R :=
  S.min 𝟙 (S.max 𝟘 x)

theorem clipUnit_mem_unit (x : R) : 𝟘 ≼ clipUnit x ∧ clipUnit x ≼ 𝟙 := by
  unfold clipUnit
  constructor
  · exact S.le_min S.zero_le_one (S.le_max_left 𝟘 x)
  · exact S.min_le_left 𝟙 (S.max 𝟘 x)

theorem clipUnit_one : clipUnit (R := R) 𝟙 = 𝟙 := by
  unfold clipUnit
  rw [max_eq_right S.zero_le_one, min_eq_left (S.le_refl 𝟙)]

theorem clipUnit_zero : clipUnit (R := R) 𝟘 = 𝟘 := by
  unfold clipUnit
  rw [max_eq_left (S.le_refl 𝟘), min_eq_right S.zero_le_one]

theorem clipUnit_ge_of_mem_unit {x y : R}
    (hy1 : y ≼ 𝟙) (hxy : y ≼ x) : y ≼ clipUnit x := by
  unfold clipUnit
  exact S.le_min hy1 (S.le_trans hxy (S.le_max_right 𝟘 x))

/-- Convex combination of two elements in `[0, 1]` remains in `[0, 1]`. -/
theorem convex_comb_mem_unit {t a b : R}
    (ht0 : 𝟘 ≼ t) (ht1 : t ≼ 𝟙)
    (ha0 : 𝟘 ≼ a) (ha1 : a ≼ 𝟙)
    (hb0 : 𝟘 ≼ b) (hb1 : b ≼ 𝟙) :
    𝟘 ≼ ((𝟙 ⊟ t) ⊠ a) ⊞ (t ⊠ b) ∧ ((𝟙 ⊟ t) ⊠ a) ⊞ (t ⊠ b) ≼ 𝟙 := by
  have h1mt : 𝟘 ≼ 𝟙 ⊟ t := S.sub_nonneg_of_le ht1
  constructor
  · exact add_nonneg (mul_nonneg h1mt ha0) (mul_nonneg ht0 hb0)
  · have h1 : (𝟙 ⊟ t) ⊠ a ≼ (𝟙 ⊟ t) ⊠ 𝟙 := S.mul_le_mul_of_nonneg_left ha1 h1mt
    have h2 : t ⊠ b ≼ t ⊠ 𝟙 := S.mul_le_mul_of_nonneg_left hb1 ht0
    have hsum := S.add_le_add h1 h2
    rw [S.mul_one, S.mul_one, S.sub_add_cancel] at hsum
    exact hsum

/-- Finite sum over `Fin n` in `R`. -/
def finSum : {n : Nat} → (Fin n → R) → R
  | 0, _ => 𝟘
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ ⊞ finSum (fun i => f i.succ)

theorem finSum_zero : ∀ {n : Nat}, finSum (fun _ : Fin n => (𝟘 : R)) = 𝟘
  | 0 => rfl
  | n + 1 => by
    simp only [finSum]
    rw [finSum_zero, S.zero_add]

theorem finSum_add : ∀ {n : Nat} (f g : Fin n → R),
    finSum (fun i => f i ⊞ g i) = finSum f ⊞ finSum g
  | 0, _, _ => (S.zero_add 𝟘).symm
  | n + 1, f, g => by
    simp only [finSum]
    rw [finSum_add, S.add_assoc, S.add_assoc]
    have hmid : g ⟨0, Nat.zero_lt_succ n⟩ ⊞ (finSum (fun i => f i.succ) ⊞ finSum (fun i => g i.succ)) =
                finSum (fun i => f i.succ) ⊞ (g ⟨0, Nat.zero_lt_succ n⟩ ⊞ finSum (fun i => g i.succ)) := by
      rw [← S.add_assoc, S.add_comm (g _), S.add_assoc]
    rw [hmid]

theorem finSum_mul_left : ∀ {n : Nat} (c : R) (f : Fin n → R),
    c ⊠ finSum f = finSum (fun i => c ⊠ f i)
  | 0, c, _ => S.mul_zero c
  | n + 1, c, f => by
    simp only [finSum]
    rw [S.left_distrib, finSum_mul_left]

theorem finSum_mul_right : ∀ {n : Nat} (f : Fin n → R) (c : R),
    finSum f ⊠ c = finSum (fun i => f i ⊠ c)
  | 0, _, c => S.zero_mul c
  | n + 1, f, c => by
    simp only [finSum]
    rw [S.right_distrib, finSum_mul_right]

theorem finSum_le_finSum : ∀ {n : Nat} {f g : Fin n → R},
    (∀ i, f i ≼ g i) → finSum f ≼ finSum g
  | 0, _, _, _ => S.le_refl 𝟘
  | n + 1, f, g, h => by
    simp only [finSum]
    exact S.add_le_add (h ⟨0, Nat.zero_lt_succ n⟩)
      (finSum_le_finSum (fun i => h i.succ))

theorem finSum_eq_zero_of_all_zero : ∀ {n : Nat} {f : Fin n → R},
    (∀ i, f i = 𝟘) → finSum f = 𝟘
  | 0, _, _ => rfl
  | n + 1, f, h => by
    simp only [finSum]
    rw [h ⟨0, Nat.zero_lt_succ n⟩, finSum_eq_zero_of_all_zero (fun i => h i.succ), S.zero_add]

theorem finSum_nonneg : ∀ {n : Nat} {f : Fin n → R},
    (∀ i, 𝟘 ≼ f i) → 𝟘 ≼ finSum f
  | 0, _, _ => S.le_refl 𝟘
  | n + 1, f, h => by
    simp only [finSum]
    exact add_nonneg (h ⟨0, Nat.zero_lt_succ n⟩) (finSum_nonneg (fun i => h i.succ))

/-- Natural-number scalar multiple `n · x` via repeated addition. -/
def natScale : Nat → R → R
  | 0, _ => 𝟘
  | n + 1, x => natScale n x ⊞ x

end Lemmas

end MGDAN
